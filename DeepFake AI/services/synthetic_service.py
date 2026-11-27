"""
Synthetic AI Image Detection Service for DeepFake AI Platform.

This module is responsible for:
1. Loading the local pretrained Vision Transformer model (dima806/ai_vs_real_image_detection).
2. Caching the model in memory (Singleton Pattern) so it loads once across requests.
3. Preprocessing user-uploaded images into normalized 224x224 RGB PyTorch tensors.
4. Performing inference on CPU in evaluation mode with torch.inference_mode().
5. Mapping probabilities to verified class labels from config.json:
   - Index 0: REAL (Real photograph) -> display_name: "REAL_PHOTO"
   - Index 1: FAKE (AI-generated synthetic image) -> display_name: "AI_GENERATED"
"""

import time
from pathlib import Path
from typing import Union, BinaryIO, Dict, Any, Tuple

import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification

# Global cache for the loaded synthetic model and image processor (Singleton Pattern)
_synthetic_model: Union[ViTForImageClassification, None] = None
_synthetic_processor: Union[ViTImageProcessor, None] = None
_device: torch.device = torch.device("cpu")

# Verified label mapping from official config.json and training documentation:
# id2label: {0: 'REAL', 1: 'FAKE'}
LABEL_MAPPING = {
    0: {
        "tag": "REAL",
        "display_name": "REAL_PHOTO",
        "description": "Authentic photograph exhibiting natural camera optical/sensor characteristics."
    },
    1: {
        "tag": "FAKE",
        "display_name": "AI_GENERATED",
        "description": "Generative synthetic image displaying diffusion/AI synthesis artifacts."
    }
}


def get_default_synthetic_model_dir() -> Path:
    """
    Locates the verified local synthetic AI detector model directory dynamically.
    Checks the standard project structure relative to this file.
    """
    base_dir = Path(__file__).resolve().parent.parent
    candidate = base_dir / "DeepFake AI" / "models" / "ai-image-detector"
    
    if candidate.exists() and (candidate / "model.safetensors").exists():
        return candidate
    
    # Fallback if structure is flattened
    fallback = base_dir / "models" / "ai-image-detector"
    if fallback.exists() and (fallback / "model.safetensors").exists():
        return fallback
    
    return candidate


def load_synthetic_model(
    model_dir: Union[str, Path, None] = None,
    device: str = "cpu"
) -> Tuple[ViTForImageClassification, ViTImageProcessor]:
    """
    Loads the pretrained synthetic Vision Transformer model and image processor.
    
    Implements the Singleton Pattern: if already in RAM, returns the cached instance.
    
    Args:
        model_dir: Optional path to the model directory.
        device: Device to run inference on ('cpu' by default).
        
    Returns:
        tuple of (model, image_processor)
    """
    global _synthetic_model, _synthetic_processor, _device

    # Return cached instance if already loaded (load once guarantee)
    if _synthetic_model is not None and _synthetic_processor is not None:
        return _synthetic_model, _synthetic_processor

    target_dir = Path(model_dir) if model_dir else get_default_synthetic_model_dir()
    weights_path = target_dir / "model.safetensors"

    if not target_dir.exists():
        raise FileNotFoundError(
            f"Synthetic model directory not found at: {target_dir}. "
            "Please ensure the pretrained model files are present."
        )

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Synthetic model weights (model.safetensors) not found at: {weights_path}."
        )

    _device = torch.device(device)

    # 1. Load Image Processor
    _synthetic_processor = ViTImageProcessor.from_pretrained(
        str(target_dir),
        local_files_only=True
    )

    # 2. Load Model Architecture
    _synthetic_model = ViTForImageClassification.from_pretrained(
        str(target_dir),
        local_files_only=True
    )

    # 3. Put model in Evaluation mode on target device
    _synthetic_model.to(_device)
    _synthetic_model.eval()

    return _synthetic_model, _synthetic_processor


def is_synthetic_model_loaded() -> bool:
    """Checks whether the synthetic detection model is currently resident in memory."""
    return _synthetic_model is not None and _synthetic_processor is not None


def preprocess_synthetic_image(
    image_input: Union[str, Path, BinaryIO, Image.Image]
) -> Tuple[Dict[str, torch.Tensor], Tuple[int, int]]:
    """
    Converts and normalizes an input image into a PyTorch tensor for the synthetic detector.
    
    Args:
        image_input: File path, file-like stream, or PIL Image.
        
    Returns:
        tuple of (preprocessed_tensor_dict, original_dimensions)
    """
    global _synthetic_processor

    if _synthetic_processor is None:
        load_synthetic_model()

    image: Image.Image

    try:
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                raise FileNotFoundError(f"Image file does not exist: {img_path}")
            image = Image.open(str(img_path))

        elif hasattr(image_input, "read"):
            if hasattr(image_input, "seek"):
                image_input.seek(0)
            image = Image.open(image_input)

        elif isinstance(image_input, Image.Image):
            image = image_input

        else:
            raise TypeError(
                f"Unsupported image input type: {type(image_input)}. "
                "Expected file path, file-like stream, or PIL.Image."
            )

        original_dimensions = image.size

        # Convert to RGB (removes alpha channels or grayscale issues)
        image = image.convert("RGB")

        # Apply processor (resizes to 224x224 and normalizes with mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
        inputs = _synthetic_processor(images=image, return_tensors="pt")
        return inputs, original_dimensions

    except Exception as exc:
        raise ValueError(f"Failed to decode image for synthetic detection: {str(exc)}") from exc


def predict_synthetic_image(
    image_input: Union[str, Path, BinaryIO, Image.Image],
    device: Union[str, None] = None
) -> Dict[str, Any]:
    """
    Performs AI-generated synthetic image detection on an input image.
    
    Args:
        image_input: File path, file-like object, or PIL Image.
        device: Optional device override ('cpu' by default).
        
    Returns:
        Dictionary containing prediction results, confidence score,
        individual class probabilities, raw logits, and inference time.
    """
    global _synthetic_model, _device

    try:
        if _synthetic_model is None:
            load_synthetic_model(device=device or "cpu")

        active_device = torch.device(device) if device else _device

        # Preprocess input
        inputs, original_dimensions = preprocess_synthetic_image(image_input)
        inputs = {k: v.to(active_device) for k, v in inputs.items()}

        # Measure inference latency
        t_start = time.perf_counter()

        with torch.inference_mode():
            outputs = _synthetic_model(**inputs)
            logits = outputs.logits
            # Softmax to convert raw logits into valid probabilities [0.0 to 1.0]
            probabilities = torch.softmax(logits, dim=1)[0]

        latency_ms = (time.perf_counter() - t_start) * 1000

        prob_real = float(probabilities[0].item())
        prob_fake = float(probabilities[1].item())

        # Label rule from verified config:
        # Index 0: REAL, Index 1: FAKE
        predicted_idx = 1 if prob_fake > 0.5 else 0
        winning_prob = prob_fake if predicted_idx == 1 else prob_real

        predicted_tag = LABEL_MAPPING[predicted_idx]["tag"]
        display_label = LABEL_MAPPING[predicted_idx]["display_name"]
        description = LABEL_MAPPING[predicted_idx]["description"]

        return {
            "success": True,
            "prediction": display_label,                     # "AI_GENERATED" or "REAL_PHOTO"
            "raw_prediction": predicted_tag,                 # "FAKE" or "REAL"
            "confidence": round(winning_prob * 100, 2),       # e.g., 94.20 (%)
            "class_index": predicted_idx,                    # 0 or 1
            "description": description,
            "probabilities": {
                "real_photo": round(prob_real, 4),
                "ai_generated": round(prob_fake, 4)
            },
            "raw_logits": {
                "real": round(float(logits[0][0].item()), 4),
                "fake": round(float(logits[0][1].item()), 4)
            },
            "image_dimensions": {
                "width": original_dimensions[0],
                "height": original_dimensions[1]
            },
            "device": str(active_device),
            "inference_time_ms": round(latency_ms, 2)
        }

    except Exception as exc:
        return {
            "success": False,
            "error": str(exc)
        }

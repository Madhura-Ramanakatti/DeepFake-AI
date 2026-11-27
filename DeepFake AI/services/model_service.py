"""
Model Prediction Service for DeepFake AI Detection Platform.

This module is responsible for:
1. Loading the local pretrained Vision Transformer (ViT) deepfake detection model.
2. Caching the model in memory (Singleton Pattern) so it loads only once.
3. Preprocessing user-uploaded images into normalized PyTorch tensors.
4. Performing inference on CPU (using eval mode and torch.inference_mode).
5. Mapping probabilities to verified class labels:
   - Index 0: 0_real (REAL)
   - Index 1: 1_fake (FAKE)
"""

import os
import time
from pathlib import Path
from typing import Union, BinaryIO, Dict, Any, Tuple

import torch
import safetensors.torch
from PIL import Image
from transformers import ViTFeatureExtractor, ViTForImageClassification

# Global cache for the loaded model and feature extractor (Singleton Pattern)
_model: Union[ViTForImageClassification, None] = None
_feature_extractor: Union[ViTFeatureExtractor, None] = None
_device: torch.device = torch.device("cpu")

# Verified label mapping from author's training configuration and README.md
LABEL_MAPPING = {
    0: {
        "tag": "0_real",
        "display_name": "REAL"
    },
    1: {
        "tag": "1_fake",
        "display_name": "FAKE"
    }
}


def get_default_model_dir() -> Path:
    """
    Locates the verified local model directory dynamically.
    Checks the standard project structure relative to this file.
    """
    # BASE_DIR is the project root (C:\...\DeepFake AI\DeepFake AI)
    base_dir = Path(__file__).resolve().parent.parent
    candidate = base_dir / "DeepFake AI" / "models" / "deepfake-image-detector"
    
    if candidate.exists() and (candidate / "model.safetensors").exists():
        return candidate
    
    # Fallback to direct models/ directory if structure is flattened
    fallback = base_dir / "models" / "deepfake-image-detector"
    if fallback.exists() and (fallback / "model.safetensors").exists():
        return fallback
    
    return candidate


def load_model(
    model_dir: Union[str, Path, None] = None,
    device: str = "cpu"
) -> Tuple[ViTForImageClassification, ViTFeatureExtractor]:
    """
    Loads the pretrained Vision Transformer model and feature extractor from disk.
    
    Implements the Singleton Pattern: if the model is already in RAM,
    it returns the cached instance immediately without re-reading the disk.
    
    Args:
        model_dir: Optional path to the model directory.
        device: Device to run inference on ('cpu' by default).
        
    Returns:
        tuple of (model, feature_extractor)
    """
    global _model, _feature_extractor, _device

    # Return cached instance if already loaded (load once guarantee)
    if _model is not None and _feature_extractor is not None:
        return _model, _feature_extractor

    target_dir = Path(model_dir) if model_dir else get_default_model_dir()
    weights_path = target_dir / "model.safetensors"

    if not target_dir.exists():
        raise FileNotFoundError(
            f"Model directory not found at: {target_dir}. "
            "Please ensure the pretrained model files are present."
        )

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights file (model.safetensors) not found at: {weights_path}. "
            "Please verify model download in Phase 2."
        )

    _device = torch.device(device)

    # 1. Load Feature Extractor / Image Processor
    _feature_extractor = ViTFeatureExtractor.from_pretrained(
        str(target_dir),
        local_files_only=True
    )

    # 2. Load Model Architecture
    _model = ViTForImageClassification.from_pretrained(
        str(target_dir),
        local_files_only=True
    )

    # 3. Checkpoint weight alignment:
    # In this fine-tuned ViT checkpoint, the linear classifier is stored as 'classifier.1.weight'.
    # Standard Hugging Face ViT expects 'classifier.weight'.
    # We copy the trained fine-tuned weights into model.classifier so predictions use trained numbers.
    state_dict = safetensors.torch.load_file(str(weights_path))
    if "classifier.1.weight" in state_dict and "classifier.weight" not in state_dict:
        _model.classifier.weight.data.copy_(state_dict["classifier.1.weight"])
        _model.classifier.bias.data.copy_(state_dict["classifier.1.bias"])

    # 4. Put model in Evaluation mode on target device
    _model.to(_device)
    _model.eval()

    return _model, _feature_extractor


def is_model_loaded() -> bool:
    """Checks whether the model is currently resident in memory."""
    return _model is not None and _feature_extractor is not None


def preprocess_image(
    image_input: Union[str, Path, BinaryIO, Image.Image]
) -> Tuple[Dict[str, torch.Tensor], Tuple[int, int]]:
    """
    Converts and normalizes an input image into a PyTorch tensor.
    
    Supports:
    - Path string or pathlib.Path
    - File-like stream (such as Flask's request.files['file'])
    - Existing PIL Image object
    
    Args:
        image_input: The image to preprocess.
        
    Returns:
        tuple of (preprocessed_tensor_dict, original_dimensions)
    """
    global _feature_extractor

    if _feature_extractor is None:
        load_model()

    image: Image.Image

    try:
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                raise FileNotFoundError(f"Image file does not exist: {img_path}")
            image = Image.open(str(img_path))

        elif hasattr(image_input, "read"):
            # File-like object (e.g., Flask FileStorage or open file stream)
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

        # Record original dimensions (Width, Height)
        original_dimensions = image.size

        # Convert to RGB (removes alpha channels or grayscale issues)
        image = image.convert("RGB")

        # Apply ViT feature extractor (resizes to 224x224 and normalizes)
        inputs = _feature_extractor(images=image, return_tensors="pt")
        return inputs, original_dimensions

    except Exception as exc:
        raise ValueError(f"Failed to decode image: {str(exc)}") from exc


def predict_image(
    image_input: Union[str, Path, BinaryIO, Image.Image],
    device: Union[str, None] = None
) -> Dict[str, Any]:
    """
    Performs deepfake detection on an input image.
    
    Args:
        image_input: File path, file-like object, or PIL Image.
        device: Optional device override ('cpu' by default).
        
    Returns:
        Dictionary containing prediction results, confidence score,
        individual class probabilities, raw logits, and inference time.
    """
    global _model, _device

    try:
        # Guarantee model is loaded
        if _model is None:
            load_model(device=device or "cpu")

        active_device = torch.device(device) if device else _device

        # Preprocess input
        inputs, original_dimensions = preprocess_image(image_input)
        inputs = {k: v.to(active_device) for k, v in inputs.items()}

        # Measure inference latency
        t_start = time.perf_counter()

        with torch.inference_mode():
            outputs = _model(**inputs)
            logits = outputs.logits
            # Softmax to convert raw logits into valid percentages [0.0 to 1.0]
            probabilities = torch.softmax(logits, dim=1)[0]

        latency_ms = (time.perf_counter() - t_start) * 1000

        prob_real = float(probabilities[0].item())
        prob_fake = float(probabilities[1].item())

        # Author's verified classification threshold rule:
        # Index 0 is Real, Index 1 is Fake
        predicted_idx = 1 if prob_fake > 0.5 else 0
        winning_prob = prob_fake if predicted_idx == 1 else prob_real

        predicted_tag = LABEL_MAPPING[predicted_idx]["tag"]
        display_label = LABEL_MAPPING[predicted_idx]["display_name"]

        return {
            "success": True,
            "prediction": display_label,                     # "REAL" or "FAKE"
            "confidence": round(winning_prob * 100, 2),       # e.g., 90.49 (%)
            "label": predicted_tag,                          # e.g., "0_real" or "1_fake"
            "class_index": predicted_idx,                    # 0 or 1
            "probabilities": {
                "real": round(prob_real, 4),
                "fake": round(prob_fake, 4)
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

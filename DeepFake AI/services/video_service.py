"""
Video Deepfake Detection Service for DeepFake AI Platform.

This module provides:
1. Video file validation and metadata inspection (duration, FPS, frame count).
2. Evenly spaced frame extraction at ~0.5-second intervals using OpenCV for Model 1 (facial deepfakes).
3. Three-keyframe extraction (at ~15%, ~50%, ~85%) for Model 2 (synthetic generative AI detection).
4. In-memory frame conversion from OpenCV BGR to PIL RGB without writing intermediate files.
5. Dual-Pillars independent evaluation:
   - Facial Manipulation Analysis (Model 1) across all dense frames.
   - AI Generation Analysis (Model 2) across 3 distributed keyframes.
6. Graceful handling of short videos, corrupt streams, and unreadable frames.
"""

import time
from pathlib import Path
from typing import Union, Dict, Any, List

import cv2
from PIL import Image

from .model_service import predict_image
from .synthetic_service import predict_synthetic_image


def analyze_video(
    video_path: Union[str, Path],
    sample_interval: float = 0.5,
    max_frames: int = 40,
    num_synthetic_keyframes: int = 3
) -> Dict[str, Any]:
    """
    Analyzes an uploaded video using the Dual-Pillars architecture:
    - Pillar 1: Evaluates dense sampled frames (~0.5s interval) with Model 1 for facial deepfakes.
    - Pillar 2: Evaluates 3 distributed keyframes with Model 2 for synthetic AI generation.

    Args:
        video_path: Path to the video file on disk.
        sample_interval: Desired time between dense sampled frames in seconds (default 0.5s).
        max_frames: Upper safety cap on dense sampled frames to bound processing time.
        num_synthetic_keyframes: Number of distributed keyframes for synthetic detection (default 3).

    Returns:
        Structured dictionary containing independent facial and synthetic analysis blocks,
        summary statistics, frame details, and explainable guidance.
    """
    path_obj = Path(video_path)

    if not path_obj.exists():
        return {
            "success": False,
            "error": f"Video file not found at: {path_obj}"
        }

    # Open video capture stream
    cap = cv2.VideoCapture(str(path_obj))

    if not cap.isOpened():
        return {
            "success": False,
            "error": (
                "Cannot open video file. The file may be corrupted, truncated, "
                "or encoded in an unsupported codec."
            )
        }

    t_start = time.perf_counter()
    dense_frame_results: List[Dict[str, Any]] = []
    keyframe_results: List[Dict[str, Any]] = []

    try:
        # Extract video metadata
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps is None or fps <= 0 or fps > 240:
            fps = 30.0  # Fallback to standard 30 FPS if header is corrupt

        duration_seconds = total_frames / fps if total_frames > 0 else 0.0

        if total_frames <= 0:
            return {
                "success": False,
                "error": "The video contains no readable frames or is an empty container."
            }

        # -------------------------------------------------------------
        # 1. Dense Frame Sampling for Model 1 (Facial Deepfake Analysis)
        # -------------------------------------------------------------
        frame_step = max(1, int(round(fps * sample_interval)))
        current_frame_idx = 0

        while current_frame_idx < total_frames and len(dense_frame_results) < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
            ret, frame = cap.read()

            if not ret or frame is None:
                break

            timestamp = round(current_frame_idx / fps, 2)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)

            # Model 1 inference
            frame_pred = predict_image(pil_image)

            if frame_pred.get("success"):
                prob_real = frame_pred["probabilities"]["real"]
                prob_fake = frame_pred["probabilities"]["fake"]
                pred_label = frame_pred["prediction"]

                dense_frame_results.append({
                    "frame_index": current_frame_idx,
                    "timestamp_sec": timestamp,
                    "prediction": pred_label,
                    "confidence": frame_pred["confidence"],
                    "prob_real": prob_real,
                    "prob_fake": prob_fake
                })

            current_frame_idx += frame_step

        # -------------------------------------------------------------
        # 2. Sparse Keyframe Sampling for Model 2 (Synthetic AI Detection)
        # -------------------------------------------------------------
        # Distribute keyframes evenly across the video duration (e.g. 15%, 50%, 85%)
        if total_frames <= num_synthetic_keyframes:
            target_keyframe_indices = list(range(total_frames))
        else:
            fractions = [0.15, 0.50, 0.85] if num_synthetic_keyframes == 3 else [
                (i + 1) / (num_synthetic_keyframes + 1) for i in range(num_synthetic_keyframes)
            ]
            target_keyframe_indices = sorted(list(set(
                min(total_frames - 1, max(0, int(round(total_frames * frac))))
                for frac in fractions
            )))

        for kf_idx in target_keyframe_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, kf_idx)
            ret, frame = cap.read()

            if not ret or frame is None:
                continue

            timestamp = round(kf_idx / fps, 2)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)

            # Model 2 inference
            synth_pred = predict_synthetic_image(pil_image)

            if synth_pred.get("success"):
                keyframe_results.append({
                    "frame_index": kf_idx,
                    "timestamp_sec": timestamp,
                    "prediction": synth_pred["prediction"],
                    "raw_prediction": synth_pred["raw_prediction"],
                    "confidence": synth_pred["confidence"],
                    "probabilities": synth_pred["probabilities"]
                })

    except Exception as exc:
        return {
            "success": False,
            "error": f"Error during video frame processing: {str(exc)}"
        }
    finally:
        # Guarantee release of video capture resource
        cap.release()

    if not dense_frame_results:
        return {
            "success": False,
            "error": "Could not successfully decode and analyze any frames from the video."
        }

    total_latency_ms = (time.perf_counter() - t_start) * 1000
    n_analyzed = len(dense_frame_results)
    n_keyframes_analyzed = len(keyframe_results)

    # -------------------------------------------------------------
    # 3. Aggregation for Pillar 1 (Facial Deepfake Analysis)
    # -------------------------------------------------------------
    avg_real = sum(f["prob_real"] for f in dense_frame_results) / n_analyzed
    avg_fake = sum(f["prob_fake"] for f in dense_frame_results) / n_analyzed

    fake_frames_count = sum(1 for f in dense_frame_results if f["prob_fake"] > 0.5)
    real_frames_count = n_analyzed - fake_frames_count
    fake_frame_ratio = (fake_frames_count / n_analyzed) * 100

    if avg_fake > 0.50 or fake_frame_ratio >= 35.0:
        facial_pred = "FAKE"
        facial_conf = round(max(avg_fake * 100, fake_frame_ratio), 2)
        facial_status = "Facial manipulation / face-swap artifacts detected across frames"
    else:
        facial_pred = "REAL"
        facial_conf = round(avg_real * 100, 2)
        facial_status = "No facial boundary or face-swap tampering detected across frames"

    # -------------------------------------------------------------
    # 4. Aggregation for Pillar 2 (Synthetic AI Generation Analysis)
    # -------------------------------------------------------------
    if n_keyframes_analyzed > 0:
        avg_synth_fake = sum(k["probabilities"]["ai_generated"] for k in keyframe_results) / n_keyframes_analyzed
        avg_synth_real = sum(k["probabilities"]["real_photo"] for k in keyframe_results) / n_keyframes_analyzed
        synth_fake_count = sum(1 for k in keyframe_results if k["prediction"] == "AI_GENERATED")

        if synth_fake_count >= max(1, n_keyframes_analyzed // 2 + 1) or avg_synth_fake > 0.50:
            synthetic_pred = "AI_GENERATED"
            synthetic_conf = round(avg_synth_fake * 100, 2)
            synthetic_status = "Generative synthetic AI patterns detected across sampled keyframes"
        else:
            synthetic_pred = "REAL_PHOTO"
            synthetic_conf = round(avg_synth_real * 100, 2)
            synthetic_status = "Natural photographic optical characteristics observed on sampled keyframes"
    else:
        synthetic_pred = "UNKNOWN"
        synthetic_conf = 0.0
        synthetic_status = "Could not extract sufficient keyframes for synthetic evaluation"
        avg_synth_real = 0.0
        avg_synth_fake = 0.0

    keyframe_scope_note = (
        f"Synthetic analysis evaluated {n_keyframes_analyzed} distributed keyframe(s). "
        "Notice: While effective for detecting full-video generative AI synthesis, analyzing sample "
        "keyframes cannot guarantee detection of localized or brief manipulation in unsampled portions of the video."
    )

    # -------------------------------------------------------------
    # 5. Composite Explainable Guidance (Explaining Agreements/Disagreements)
    # -------------------------------------------------------------
    if facial_pred == "REAL" and synthetic_pred == "AI_GENERATED":
        composite_verdict = "AI-Generated Video (No Facial Splice)"
        composite_explanation = (
            "No facial splice or face-swap seams were detected, but sampled keyframes exhibit strong "
            "patterns of full-canvas generative AI synthesis."
        )
    elif facial_pred == "FAKE" and synthetic_pred == "REAL_PHOTO":
        composite_verdict = "Manipulated Video (Facial Deepfake)"
        composite_explanation = (
            "Sampled keyframes exhibit photographic realism, but facial regions show clear evidence "
            "of face-swapping or digital boundary manipulation across video frames."
        )
    elif facial_pred == "REAL" and synthetic_pred == "REAL_PHOTO":
        composite_verdict = "Authentic Video"
        composite_explanation = (
            "No facial manipulation was detected across dense frames, and natural camera sensor characteristics "
            "were verified across sampled keyframes."
        )
    elif facial_pred == "FAKE" and synthetic_pred == "AI_GENERATED":
        composite_verdict = "High-Risk Synthetic Media"
        composite_explanation = (
            "High-risk detection: Both facial manipulation artifacts and generative synthetic AI patterns were detected."
        )
    else:
        composite_verdict = f"{facial_pred} (Facial)"
        composite_explanation = f"Facial analysis: {facial_pred}. Synthetic analysis: {synthetic_pred}."

    return {
        "success": True,
        "media_type": "video",
        # Backward-compatible top-level keys
        "prediction": facial_pred,
        "confidence": facial_conf,
        "label": "1_fake" if facial_pred == "FAKE" else "0_real",
        "probabilities": {
            "real": round(avg_real, 4),
            "fake": round(avg_fake, 4)
        },
        # Dual-Pillars independent blocks
        "facial_analysis": {
            "model_name": "Facial Manipulation Detector (Celeb-DF ViT)",
            "prediction": facial_pred,
            "confidence": facial_conf,
            "status": facial_status,
            "frames_analyzed": n_analyzed,
            "fake_frames": fake_frames_count,
            "real_frames": real_frames_count,
            "fake_frame_ratio": round(fake_frame_ratio, 2),
            "probabilities": {
                "real": round(avg_real, 4),
                "fake": round(avg_fake, 4)
            }
        },
        "synthetic_analysis": {
            "model_name": "AI-Generated Image Detector (CIFAKE ViT)",
            "prediction": synthetic_pred,
            "confidence": synthetic_conf,
            "status": synthetic_status,
            "keyframes_requested": num_synthetic_keyframes,
            "keyframes_analyzed": n_keyframes_analyzed,
            "keyframe_scope_note": keyframe_scope_note,
            "probabilities": {
                "real_photo": round(avg_synth_real, 4),
                "ai_generated": round(avg_synth_fake, 4)
            },
            "keyframe_details": keyframe_results
        },
        "composite_verdict": {
            "title": composite_verdict,
            "explanation": composite_explanation
        },
        "summary": {
            "total_frames_in_video": total_frames,
            "frames_analyzed": n_analyzed,
            "keyframes_analyzed": n_keyframes_analyzed,
            "video_duration_seconds": round(duration_seconds, 2),
            "fps": round(fps, 2),
            "sample_interval_seconds": sample_interval,
            "fake_frames": fake_frames_count,
            "real_frames": real_frames_count,
            "fake_frame_ratio": round(fake_frame_ratio, 2)
        },
        "frame_predictions": dense_frame_results,
        "inference_time_ms": round(total_latency_ms, 2),
        "message": (
            f"Dual-pillar analysis complete: {n_analyzed} dense frames evaluated for facial integrity; "
            f"{n_keyframes_analyzed} distributed keyframe(s) evaluated for synthetic AI."
        )
    }

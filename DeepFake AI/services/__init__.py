"""
DeepFake AI Services Package
"""
from .model_service import load_model, predict_image
from .video_service import analyze_video

__all__ = ["load_model", "predict_image", "analyze_video"]

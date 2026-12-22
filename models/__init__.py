"""Model management package for pretrained 4x deep-learning super-resolution models."""

from .model_manager import (
    MODEL_REGISTRY,
    WEIGHTS_DIR,
    ModelConfig,
    download_model_weights,
    get_model_path,
    is_model_downloaded,
    load_superres_model,
)

__all__ = [
    "MODEL_REGISTRY",
    "WEIGHTS_DIR",
    "ModelConfig",
    "download_model_weights",
    "get_model_path",
    "is_model_downloaded",
    "load_superres_model",
]

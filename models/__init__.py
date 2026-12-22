"""Model management package for pretrained 4x super-resolution & face restoration."""

from .model_manager import (
    AUX_MODELS,
    MODEL_REGISTRY,
    WEIGHTS_DIR,
    ModelConfig,
    download_aux_weights,
    download_model_weights,
    get_aux_path,
    get_model_path,
    is_aux_downloaded,
    is_model_downloaded,
    load_gfpgan_session,
    load_superres_model,
)

__all__ = [
    "AUX_MODELS",
    "MODEL_REGISTRY",
    "WEIGHTS_DIR",
    "ModelConfig",
    "download_aux_weights",
    "download_model_weights",
    "get_aux_path",
    "get_model_path",
    "is_aux_downloaded",
    "is_model_downloaded",
    "load_gfpgan_session",
    "load_superres_model",
]

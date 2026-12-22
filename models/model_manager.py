"""Download, verify, and load genuine pretrained 4x super-resolution models.

Uses OpenCV's DNN Super-Resolution module (cv2.dnn_superres) with official
pretrained TensorFlow frozen graph (.pb) weights from verified repositories.
All inference runs natively on CPU without requiring PyTorch or a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import requests

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DOWNLOAD_CHUNK_SIZE = 1024 * 64  # 64 KB
DOWNLOAD_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class ModelConfig:
    """Metadata for a pretrained 4x deep-learning super-resolution model."""

    key: str
    display_name: str
    opencv_algo: str
    scale: int
    filename: str
    url: str
    approx_size_label: str
    min_valid_bytes: int
    speed_label: str
    quality_label: str
    paper_ref: str
    description: str


# Verified official OpenCV GSoC 2019 DNN SuperRes model repositories
MODEL_REGISTRY: dict[str, ModelConfig] = {
    "lapsrn_x4": ModelConfig(
        key="lapsrn_x4",
        display_name="LapSRN (4x) — Balanced",
        opencv_algo="lapsrn",
        scale=4,
        filename="LapSRN_x4.pb",
        url="https://github.com/fannymonori/TF-LapSRN/raw/master/export/LapSRN_x4.pb",
        approx_size_label="2.6 MB",
        min_valid_bytes=500_000,
        speed_label="Fast",
        quality_label="High",
        paper_ref="Lai et al., CVPR 2017",
        description=(
            "Laplacian Pyramid Super-Resolution Network progressively reconstructs "
            "high-frequency residual details across pyramid levels. Offers a strong "
            "balance between visual quality and CPU speed."
        ),
    ),
    "edsr_x4": ModelConfig(
        key="edsr_x4",
        display_name="EDSR (4x) — Highest Quality",
        opencv_algo="edsr",
        scale=4,
        filename="EDSR_x4.pb",
        url="https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x4.pb",
        approx_size_label="36.8 MB",
        min_valid_bytes=10_000_000,
        speed_label="Slower on CPU",
        quality_label="Highest",
        paper_ref="Lim et al., CVPRW 2017",
        description=(
            "Enhanced Deep Residual Network removes redundant batch-normalization "
            "layers and uses deep residual blocks trained on DIV2K for sharper, "
            "more accurate textures. Recommended for smaller images on CPU."
        ),
    ),
    "espcn_x4": ModelConfig(
        key="espcn_x4",
        display_name="ESPCN (4x) — Fast",
        opencv_algo="espcn",
        scale=4,
        filename="ESPCN_x4.pb",
        url="https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x4.pb",
        approx_size_label="98 KB",
        min_valid_bytes=50_000,
        speed_label="Very Fast",
        quality_label="Good",
        paper_ref="Shi et al., CVPR 2016",
        description=(
            "Efficient Sub-Pixel Convolutional Neural Network operates in "
            "low-resolution feature space and performs upscaling only at the final "
            "sub-pixel shuffle layer for rapid CPU inference."
        ),
    ),
    "fsrcnn_x4": ModelConfig(
        key="fsrcnn_x4",
        display_name="FSRCNN (4x) — Ultra Fast",
        opencv_algo="fsrcnn",
        scale=4,
        filename="FSRCNN_x4.pb",
        url="https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x4.pb",
        approx_size_label="41 KB",
        min_valid_bytes=20_000,
        speed_label="Ultra Fast",
        quality_label="Good",
        paper_ref="Dong et al., ECCV 2016",
        description=(
            "Fast Super-Resolution Convolutional Neural Network uses a compact "
            "hourglass CNN with a learned deconvolution layer to reconstruct 4x "
            "images in minimal time on CPU."
        ),
    ),
}


def get_model_path(model_key: str) -> Path:
    """Return the local filesystem path for a model's .pb weight file."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: {model_key!r}")
    return WEIGHTS_DIR / MODEL_REGISTRY[model_key].filename


def is_model_downloaded(model_key: str) -> bool:
    """Check whether a valid weight file already exists locally."""
    if model_key not in MODEL_REGISTRY:
        return False
    config = MODEL_REGISTRY[model_key]
    path = get_model_path(model_key)
    return path.is_file() and path.stat().st_size >= config.min_valid_bytes


def download_model_weights(
    model_key: str,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Download pretrained model weights if missing or incomplete.

    Streams to a temporary file and renames atomically once validated so
    interrupted downloads never leave corrupted .pb files behind.
    """
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: {model_key!r}")

    config = MODEL_REGISTRY[model_key]
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = get_model_path(model_key)

    if is_model_downloaded(model_key):
        return target_path

    # Remove stale or truncated file before downloading fresh weights
    if target_path.exists():
        target_path.unlink()

    temp_path = target_path.with_suffix(".pb.tmp")
    if temp_path.exists():
        temp_path.unlink()

    try:
        if progress_callback:
            progress_callback(0.0, f"Connecting to download {config.filename}...")

        with requests.get(
            config.url,
            stream=True,
            timeout=DOWNLOAD_TIMEOUT_SECONDS,
            allow_redirects=True,
        ) as response:
            response.raise_for_status()

            total_bytes = int(response.headers.get("content-length", 0))
            downloaded_bytes = 0

            with open(temp_path, "wb") as file_handle:
                for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                    if not chunk:
                        continue
                    file_handle.write(chunk)
                    downloaded_bytes += len(chunk)

                    if progress_callback:
                        if total_bytes > 0:
                            fraction = min(downloaded_bytes / total_bytes, 1.0)
                            downloaded_mb = downloaded_bytes / (1024 * 1024)
                            total_mb = total_bytes / (1024 * 1024)
                            progress_callback(
                                fraction,
                                f"Downloading {config.filename}: "
                                f"{downloaded_mb:.2f} / {total_mb:.2f} MB",
                            )
                        else:
                            downloaded_mb = downloaded_bytes / (1024 * 1024)
                            progress_callback(
                                0.5,
                                f"Downloading {config.filename}: {downloaded_mb:.2f} MB",
                            )

        final_size = temp_path.stat().st_size if temp_path.exists() else 0
        if final_size < config.min_valid_bytes:
            raise RuntimeError(
                f"Downloaded file for {config.filename} appears incomplete or invalid "
                f"({final_size} bytes received, expected at least {config.min_valid_bytes} bytes)."
            )

        temp_path.replace(target_path)

        if progress_callback:
            progress_callback(1.0, f"{config.filename} downloaded successfully.")

        return target_path

    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(
            f"Failed to download model weights for '{config.display_name}' from "
            f"{config.url}. Check your internet connection and try again. Details: {exc}"
        ) from exc


def load_superres_model(model_key: str):
    """Load and configure an OpenCV DNN Super-Resolution model for CPU inference."""
    if not hasattr(cv2, "dnn_superres"):
        raise RuntimeError(
            "OpenCV DNN Super-Resolution module (cv2.dnn_superres) is not available. "
            "Please install 'opencv-contrib-python-headless' instead of 'opencv-python'."
        )

    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: {model_key!r}")

    config = MODEL_REGISTRY[model_key]
    model_path = get_model_path(model_key)

    if not is_model_downloaded(model_key):
        download_model_weights(model_key)

    try:
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(model_path))
        sr.setModel(config.opencv_algo, config.scale)
        # Explicitly prefer CPU backend/target when supported by the OpenCV build
        if hasattr(sr, "setPreferableBackend") and hasattr(sr, "setPreferableTarget"):
            sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return sr
    except Exception as exc:
        raise RuntimeError(
            f"Could not initialize '{config.display_name}' from {model_path}. "
            f"If the file is corrupted, delete it and reload the app. Details: {exc}"
        ) from exc

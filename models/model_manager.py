"""Download, verify, and load genuine pretrained 4x super-resolution models.

Supports two lightweight, CPU-only deep-learning backends:
1. ONNX Runtime (Real-ESRGAN blind real-world SR): removes blur, noise, and
   JPEG compression artifacts while reconstructing crisp 4x details.
2. OpenCV DNN SuperRes (classic CNN SR: LapSRN, EDSR, ESPCN, FSRCNN): fast
   PSNR-oriented baselines best suited for clean, unblurred low-res images.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import onnxruntime as ort
import requests

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DOWNLOAD_CHUNK_SIZE = 1024 * 64  # 64 KB
DOWNLOAD_TIMEOUT_SECONDS = 180


@dataclass(frozen=True)
class ModelConfig:
    """Metadata for a pretrained 4x deep-learning super-resolution model."""

    key: str
    display_name: str
    backend: str  # "onnx" or "opencv_dnn"
    opencv_algo: str  # Used only when backend == "opencv_dnn"
    category: str
    scale: int
    filename: str
    url: str
    approx_size_label: str
    min_valid_bytes: int
    speed_label: str
    quality_label: str
    paper_ref: str
    description: str


# Verified official repositories (Hugging Face ONNX exports + OpenCV GSoC 2019 .pb)
MODEL_REGISTRY: dict[str, ModelConfig] = {
    "realesrgan_x4plus": ModelConfig(
        key="realesrgan_x4plus",
        display_name="Real-ESRGAN x4plus — Best Clarity (Recommended)",
        backend="onnx",
        opencv_algo="",
        category="Blind Real-World SR (GAN)",
        scale=4,
        filename="real_esrgan_x4.onnx",
        url="https://huggingface.co/SceneWorks/real-esrgan-onnx/resolve/main/real_esrgan_x4.onnx",
        approx_size_label="64.0 MB",
        min_valid_bytes=40_000_000,
        speed_label="Moderate on CPU",
        quality_label="Highest (Sharp & Clean)",
        paper_ref="Wang et al., ICCVW 2021",
        description=(
            "23-block RRDBNet GAN trained on real-world degradations (blur, noise, "
            "and JPEG compression). Produces dramatically sharper, clearer edges "
            "and textures on real blurry photos compared to classical CNNs."
        ),
    ),
    "realesr_general_x4v3": ModelConfig(
        key="realesr_general_x4v3",
        display_name="Real-ESRGAN General x4v3 — Fast & Sharp",
        backend="onnx",
        opencv_algo="",
        category="Blind Real-World SR (Compact)",
        scale=4,
        filename="realesr-general-x4v3.onnx",
        url="https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx",
        approx_size_label="4.6 MB",
        min_valid_bytes=3_000_000,
        speed_label="Very Fast",
        quality_label="Very High (Balanced)",
        paper_ref="Wang et al., Real-ESRGAN v0.2.5",
        description=(
            "Compact SRVGGNetCompact architecture trained for real-world photos "
            "and compressed JPEGs. Removes light blur and artifacts rapidly on CPU."
        ),
    ),
    "lapsrn_x4": ModelConfig(
        key="lapsrn_x4",
        display_name="LapSRN (4x) — Classic CNN",
        backend="opencv_dnn",
        opencv_algo="lapsrn",
        category="Classic CNN Baseline",
        scale=4,
        filename="LapSRN_x4.pb",
        url="https://github.com/fannymonori/TF-LapSRN/raw/master/export/LapSRN_x4.pb",
        approx_size_label="2.6 MB",
        min_valid_bytes=500_000,
        speed_label="Fast",
        quality_label="Clean Inputs Only",
        paper_ref="Lai et al., CVPR 2017",
        description=(
            "Laplacian Pyramid CNN trained on clean bicubic-downsampled images. "
            "Good classic baseline, though it preserves blur in real blurry photos."
        ),
    ),
    "edsr_x4": ModelConfig(
        key="edsr_x4",
        display_name="EDSR (4x) — Classic Deep CNN",
        backend="opencv_dnn",
        opencv_algo="edsr",
        category="Classic CNN Baseline",
        scale=4,
        filename="EDSR_x4.pb",
        url="https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x4.pb",
        approx_size_label="36.8 MB",
        min_valid_bytes=10_000_000,
        speed_label="Slower on CPU",
        quality_label="Clean Inputs Only",
        paper_ref="Lim et al., CVPRW 2017",
        description=(
            "Enhanced Deep Residual Network trained on DIV2K clean pairs. Strong "
            "academic CNN baseline, though it cannot remove existing blur or JPEG noise."
        ),
    ),
    "espcn_x4": ModelConfig(
        key="espcn_x4",
        display_name="ESPCN (4x) — Classic Fast CNN",
        backend="opencv_dnn",
        opencv_algo="espcn",
        category="Classic CNN Baseline",
        scale=4,
        filename="ESPCN_x4.pb",
        url="https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x4.pb",
        approx_size_label="98 KB",
        min_valid_bytes=50_000,
        speed_label="Ultra Fast",
        quality_label="Clean Inputs Only",
        paper_ref="Shi et al., CVPR 2016",
        description=(
            "Efficient Sub-Pixel CNN that performs upscaling at the final shuffle "
            "layer for instant CPU demos and baseline comparison."
        ),
    ),
    "fsrcnn_x4": ModelConfig(
        key="fsrcnn_x4",
        display_name="FSRCNN (4x) — Classic Ultra-Fast CNN",
        backend="opencv_dnn",
        opencv_algo="fsrcnn",
        category="Classic CNN Baseline",
        scale=4,
        filename="FSRCNN_x4.pb",
        url="https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x4.pb",
        approx_size_label="41 KB",
        min_valid_bytes=20_000,
        speed_label="Ultra Fast",
        quality_label="Clean Inputs Only",
        paper_ref="Dong et al., ECCV 2016",
        description=(
            "Compact hourglass CNN with a learned deconvolution layer for "
            "minimal-latency 4x CPU baseline comparison."
        ),
    ),
}


def get_model_path(model_key: str) -> Path:
    """Return the local filesystem path for a model's weight file."""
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
    interrupted downloads never leave corrupted weight files behind.
    """
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: {model_key!r}")

    config = MODEL_REGISTRY[model_key]
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = get_model_path(model_key)

    if is_model_downloaded(model_key):
        return target_path

    if target_path.exists():
        target_path.unlink()

    temp_path = target_path.with_name(f"{target_path.name}.tmp")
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


def load_superres_model(model_key: str) -> Any:
    """Load and configure a pretrained 4x model for CPU inference."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: {model_key!r}")

    config = MODEL_REGISTRY[model_key]
    model_path = get_model_path(model_key)

    if not is_model_downloaded(model_key):
        download_model_weights(model_key)

    if config.backend == "onnx":
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            return session
        except Exception as exc:
            raise RuntimeError(
                f"Could not initialize ONNX model '{config.display_name}' from "
                f"{model_path}. If the file is corrupted, delete it and reload. "
                f"Details: {exc}"
            ) from exc

    # OpenCV DNN SuperRes backend
    if not hasattr(cv2, "dnn_superres"):
        raise RuntimeError(
            "OpenCV DNN Super-Resolution module (cv2.dnn_superres) is not available. "
            "Please install 'opencv-contrib-python-headless>=4.10.0.84,<5.0.0'."
        )

    try:
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(model_path))
        sr.setModel(config.opencv_algo, config.scale)
        if hasattr(sr, "setPreferableBackend") and hasattr(sr, "setPreferableTarget"):
            sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return sr
    except Exception as exc:
        raise RuntimeError(
            f"Could not initialize '{config.display_name}' from {model_path}. "
            f"If the file is corrupted, delete it and reload the app. Details: {exc}"
        ) from exc

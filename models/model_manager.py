"""Download, verify, and load genuine pretrained 4x super-resolution models.

Supports three lightweight, CPU-only deep-learning backends:
1. Two-stage Real-ESRGAN x4plus + GFPGAN v1.4 (ONNX Runtime + YuNet):
   dramatically restores blurry portraits AND general photos with HD detail.
2. ONNX Runtime (Real-ESRGAN blind real-world SR): removes blur, noise, and
   JPEG compression artifacts while reconstructing crisp 4x details.
3. OpenCV DNN SuperRes (classic CNN SR: LapSRN, EDSR, ESPCN, FSRCNN): fast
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
DOWNLOAD_TIMEOUT_SECONDS = 300


@dataclass(frozen=True)
class ModelConfig:
    """Metadata for a pretrained 4x deep-learning super-resolution model."""

    key: str
    display_name: str
    backend: str  # "onnx_gfpgan", "onnx", or "opencv_dnn"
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


@dataclass(frozen=True)
class AuxModelConfig:
    """Auxiliary model weight file used by multi-stage pipelines."""

    key: str
    filename: str
    url: str
    approx_size_label: str
    min_valid_bytes: int


# Auxiliary models for two-stage Real-ESRGAN + GFPGAN portrait enhancement
AUX_MODELS: dict[str, AuxModelConfig] = {
    "yunet": AuxModelConfig(
        key="yunet",
        filename="face_detection_yunet_2023mar.onnx",
        url="https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        approx_size_label="0.22 MB",
        min_valid_bytes=150_000,
    ),
    "gfpgan": AuxModelConfig(
        key="gfpgan",
        filename="GFPGANv1.4.onnx",
        url="https://huggingface.co/Neus/GFPGANv1.4/resolve/main/GFPGANv1.4.onnx",
        approx_size_label="324.5 MB",
        min_valid_bytes=250_000_000,
    ),
}


# Verified official repositories (Hugging Face ONNX exports + OpenCV GSoC 2019 .pb)
MODEL_REGISTRY: dict[str, ModelConfig] = {
    "realesrgan_gfpgan_x4": ModelConfig(
        key="realesrgan_gfpgan_x4",
        display_name="Real-ESRGAN x4plus + GFPGAN v1.4 — Ultra HD (Best)",
        backend="onnx_gfpgan",
        opencv_algo="",
        category="4x SR + HD Face Restoration",
        scale=4,
        filename="real_esrgan_x4.onnx",
        url="https://huggingface.co/SceneWorks/real-esrgan-onnx/resolve/main/real_esrgan_x4.onnx",
        approx_size_label="388.7 MB total",
        min_valid_bytes=40_000_000,
        speed_label="Moderate on CPU",
        quality_label="Ultra HD (Sharp Faces & Details)",
        paper_ref="Wang et al., CVPR/ICCVW 2021",
        description=(
            "Two-stage studio-grade pipeline: Real-ESRGAN x4plus sharpens the entire "
            "image by 4x (hair, clothing, hands, background), then GFPGAN v1.4 with "
            "YuNet 5-point alignment restores photorealistic eyes, eyebrows, lips, "
            "and skin detail on every detected face."
        ),
    ),
    "realesrgan_x4plus": ModelConfig(
        key="realesrgan_x4plus",
        display_name="Real-ESRGAN x4plus — General Photos (64 MB)",
        backend="onnx",
        opencv_algo="",
        category="Blind Real-World SR (GAN)",
        scale=4,
        filename="real_esrgan_x4.onnx",
        url="https://huggingface.co/SceneWorks/real-esrgan-onnx/resolve/main/real_esrgan_x4.onnx",
        approx_size_label="64.0 MB",
        min_valid_bytes=40_000_000,
        speed_label="Moderate on CPU",
        quality_label="High (Sharp & Clean)",
        paper_ref="Wang et al., ICCVW 2021",
        description=(
            "23-block RRDBNet GAN trained on real-world degradations (blur, noise, "
            "and JPEG compression). Great for general scenes, products, buildings, "
            "and landscapes — lighter memory footprint for Streamlit Cloud."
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


def _stream_download(
    url: str,
    target_path: Path,
    min_valid_bytes: int,
    label: str,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Safely download a weight file to a temp path and atomically validate/move."""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if target_path.is_file() and target_path.stat().st_size >= min_valid_bytes:
        return target_path

    if target_path.exists():
        target_path.unlink()

    temp_path = target_path.with_name(f"{target_path.name}.tmp")
    if temp_path.exists():
        temp_path.unlink()

    try:
        if progress_callback:
            progress_callback(0.0, f"Connecting to download {target_path.name}...")

        with requests.get(
            url,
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
                        downloaded_mb = downloaded_bytes / (1024 * 1024)
                        if total_bytes > 0:
                            fraction = min(downloaded_bytes / total_bytes, 1.0)
                            total_mb = total_bytes / (1024 * 1024)
                            progress_callback(
                                fraction,
                                f"Downloading {target_path.name}: "
                                f"{downloaded_mb:.1f} / {total_mb:.1f} MB",
                            )
                        else:
                            progress_callback(
                                0.5,
                                f"Downloading {target_path.name}: {downloaded_mb:.1f} MB",
                            )

        final_size = temp_path.stat().st_size if temp_path.exists() else 0
        if final_size < min_valid_bytes:
            raise RuntimeError(
                f"Downloaded file for {target_path.name} appears incomplete "
                f"({final_size} bytes received, expected >= {min_valid_bytes})."
            )

        temp_path.replace(target_path)
        if progress_callback:
            progress_callback(1.0, f"{target_path.name} downloaded successfully.")
        return target_path

    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(
            f"Failed to download weights for '{label}' from {url}. "
            f"Check your internet connection and try again. Details: {exc}"
        ) from exc


def get_model_path(model_key: str) -> Path:
    """Return the local filesystem path for a model's primary weight file."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: {model_key!r}")
    return WEIGHTS_DIR / MODEL_REGISTRY[model_key].filename


def get_aux_path(aux_key: str) -> Path:
    """Return the local filesystem path for an auxiliary model weight file."""
    if aux_key not in AUX_MODELS:
        raise ValueError(f"Unknown auxiliary model key: {aux_key!r}")
    return WEIGHTS_DIR / AUX_MODELS[aux_key].filename


def is_aux_downloaded(aux_key: str) -> bool:
    """Check whether a valid auxiliary weight file exists locally."""
    if aux_key not in AUX_MODELS:
        return False
    cfg = AUX_MODELS[aux_key]
    path = get_aux_path(aux_key)
    return path.is_file() and path.stat().st_size >= cfg.min_valid_bytes


def is_model_downloaded(model_key: str) -> bool:
    """Check whether all weight files required by a model exist locally."""
    if model_key not in MODEL_REGISTRY:
        return False
    config = MODEL_REGISTRY[model_key]
    primary = get_model_path(model_key)
    primary_ok = primary.is_file() and primary.stat().st_size >= config.min_valid_bytes
    if not primary_ok:
        return False
    if config.backend == "onnx_gfpgan":
        return is_aux_downloaded("yunet") and is_aux_downloaded("gfpgan")
    return True


def download_aux_weights(
    aux_key: str,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Download an auxiliary ONNX model if missing or invalid."""
    cfg = AUX_MODELS[aux_key]
    return _stream_download(
        cfg.url,
        get_aux_path(aux_key),
        cfg.min_valid_bytes,
        cfg.filename,
        progress_callback=progress_callback,
    )


def download_model_weights(
    model_key: str,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Download all required weights for a model key if missing or incomplete."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: {model_key!r}")
    config = MODEL_REGISTRY[model_key]
    primary_path = _stream_download(
        config.url,
        get_model_path(model_key),
        config.min_valid_bytes,
        config.display_name,
        progress_callback=progress_callback,
    )
    if config.backend == "onnx_gfpgan":
        download_aux_weights("yunet", progress_callback=progress_callback)
        download_aux_weights("gfpgan", progress_callback=progress_callback)
    return primary_path


def _create_onnx_session(model_path: Path, label: str) -> ort.InferenceSession:
    """Create a low-memory CPU-only ONNX Runtime inference session.

    Disabling the CPU memory arena and memory-pattern cache prevents ONNX
    Runtime from permanently hoarding hundreds of MB of scratch buffers
    across sequential uploads (critical for Streamlit Community Cloud ~1 GB RAM).
    """
    try:
        sess_opts = ort.SessionOptions()
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.enable_mem_pattern = False
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not initialize ONNX model '{label}' from {model_path}. "
            f"If the file is corrupted, delete it and reload. Details: {exc}"
        ) from exc


def load_gfpgan_session() -> ort.InferenceSession:
    """Load the GFPGAN v1.4 ONNX session for CPU face restoration."""
    model_path = get_aux_path("gfpgan")
    if not is_aux_downloaded("gfpgan"):
        download_aux_weights("gfpgan")
    return _create_onnx_session(model_path, "GFPGAN v1.4")


def load_superres_model(model_key: str) -> Any:
    """Load and configure a pretrained 4x model for CPU inference."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: {model_key!r}")

    config = MODEL_REGISTRY[model_key]
    model_path = get_model_path(model_key)

    if not is_model_downloaded(model_key):
        download_model_weights(model_key)

    if config.backend in ("onnx", "onnx_gfpgan"):
        return _create_onnx_session(model_path, config.display_name)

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

"""Image processing utilities built with Pillow, NumPy, and OpenCV."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MIN_INPUT_DIMENSION = 16
MAX_INPUT_DIMENSION = 1024


def validate_and_load_image(
    file_bytes: bytes,
    filename: str,
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
    min_dim: int = MIN_INPUT_DIMENSION,
    max_dim: int = MAX_INPUT_DIMENSION,
) -> Image.Image:
    """Validate uploaded bytes and return a properly oriented Pillow Image.

    Raises ValueError with a beginner-friendly message when validation fails.
    """
    if not file_bytes:
        raise ValueError("The uploaded file is empty. Please choose a valid image.")

    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{extension or 'unknown'}'. "
            "Please upload a JPG, JPEG, or PNG image."
        )

    if len(file_bytes) > max_file_size_bytes:
        raise ValueError(
            f"File is too large ({format_file_size(len(file_bytes))}). "
            f"Maximum allowed size is {MAX_FILE_SIZE_MB} MB."
        )

    # First pass: verify file integrity without decoding full pixel buffer
    try:
        with Image.open(io.BytesIO(file_bytes)) as check_img:
            img_format = (check_img.format or "").upper()
            check_img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(
            "This file could not be read as a valid image. "
            "It may be corrupted or renamed from another format."
        ) from exc

    if img_format not in ALLOWED_PIL_FORMATS:
        raise ValueError(
            f"Detected image format '{img_format or 'unknown'}' is not supported. "
            "Please upload a genuine JPG, JPEG, or PNG file."
        )

    # Second pass: load pixel data and normalize EXIF orientation
    try:
        with Image.open(io.BytesIO(file_bytes)) as loaded_img:
            loaded_img.load()
            image = ImageOps.exif_transpose(loaded_img).copy()
    except Exception as exc:
        raise ValueError(
            "Failed to decode pixel data from the uploaded image."
        ) from exc

    width, height = image.size
    if width < min_dim or height < min_dim:
        raise ValueError(
            f"Image is too small ({width} x {height} px). "
            f"Minimum supported size is {min_dim} x {min_dim} px."
        )

    if width > max_dim or height > max_dim:
        raise ValueError(
            f"Image is too large for reliable CPU super-resolution ({width} x {height} px). "
            f"Please upload an image up to {max_dim} x {max_dim} px so the 4x output "
            "does not exhaust memory or stall CPU inference."
        )

    # Convert paletted / unusual modes to clean RGB or RGBA
    if image.mode in ("P", "PA"):
        image = image.convert("RGBA")
    elif image.mode == "LA":
        image = image.convert("RGBA")
    elif image.mode not in ("RGB", "RGBA", "L"):
        image = image.convert("RGB")

    return image


def enhance_image(
    pil_image: Image.Image,
    sr_model: Any,
    scale: int = 4,
) -> Tuple[Image.Image, float]:
    """Run genuine deep-learning 4x super-resolution on a Pillow Image.

    Converts the image between Pillow (RGB/RGBA/L) and OpenCV (BGR),
    executes the neural network on CPU, preserves transparency or grayscale
    mode when present, and returns (enhanced_image, inference_time_seconds).
    """
    original_mode = pil_image.mode
    alpha_channel: np.ndarray | None = None

    if original_mode == "RGBA":
        rgba_np = np.array(pil_image)
        rgb_np = rgba_np[:, :, :3]
        alpha_channel = rgba_np[:, :, 3]
    elif original_mode == "L":
        gray_np = np.array(pil_image)
        rgb_np = cv2.cvtColor(gray_np, cv2.COLOR_GRAY2RGB)
    else:
        rgb_np = np.array(pil_image.convert("RGB"))

    # OpenCV DNN SuperRes expects 3-channel uint8 BGR input
    bgr_input = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)

    start_time = time.perf_counter()
    bgr_output = sr_model.upsample(bgr_input)
    inference_seconds = time.perf_counter() - start_time

    if bgr_output is None or bgr_output.size == 0:
        raise RuntimeError("The super-resolution model returned an empty output.")

    rgb_output = cv2.cvtColor(bgr_output, cv2.COLOR_BGR2RGB)
    rgb_output = np.clip(rgb_output, 0, 255).astype(np.uint8)

    if original_mode == "RGBA" and alpha_channel is not None:
        out_h, out_w = rgb_output.shape[:2]
        # Resize only the transparency mask to match the DL-upscaled RGB channels
        alpha_resized = cv2.resize(
            alpha_channel,
            (out_w, out_h),
            interpolation=cv2.INTER_CUBIC,
        )
        rgba_output = np.dstack([rgb_output, alpha_resized])
        enhanced_pil = Image.fromarray(rgba_output, mode="RGBA")
    elif original_mode == "L":
        gray_output = cv2.cvtColor(rgb_output, cv2.COLOR_RGB2GRAY)
        enhanced_pil = Image.fromarray(gray_output, mode="L")
    else:
        enhanced_pil = Image.fromarray(rgb_output, mode="RGB")

    # Sanity verification of 4x scaling
    expected_w, expected_h = pil_image.width * scale, pil_image.height * scale
    if enhanced_pil.size != (expected_w, expected_h):
        raise RuntimeError(
            f"Unexpected output dimensions: got {enhanced_pil.size}, "
            f"expected ({expected_w}, {expected_h})."
        )

    return enhanced_pil, inference_seconds


def bicubic_upscale(pil_image: Image.Image, scale: int = 4) -> Image.Image:
    """Classical bicubic interpolation used strictly as a comparison baseline."""
    target_size = (pil_image.width * scale, pil_image.height * scale)
    return pil_image.resize(target_size, resample=Image.Resampling.BICUBIC)


def image_to_png_bytes(pil_image: Image.Image) -> bytes:
    """Encode a Pillow Image as lossless PNG bytes for download."""
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def get_image_stats(pil_image: Image.Image) -> dict[str, Any]:
    """Return human-readable image dimension and format statistics."""
    width, height = pil_image.size
    total_pixels = width * height
    return {
        "width": width,
        "height": height,
        "dimensions_label": f"{width} × {height} px",
        "megapixels": total_pixels / 1_000_000,
        "total_pixels": total_pixels,
        "mode": pil_image.mode,
    }


def format_file_size(num_bytes: int) -> str:
    """Format a byte count into a clean human-readable string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"

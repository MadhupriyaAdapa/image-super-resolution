"""Image processing utilities built with Pillow, NumPy, OpenCV, and ONNX Runtime."""

from __future__ import annotations

import io
import math
import time
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MIN_INPUT_DIMENSION = 16
MAX_INPUT_DIMENSION = 1024

DEFAULT_ONNX_TILE_SIZE = 192
DEFAULT_ONNX_TILE_PAD = 16


def validate_and_load_image(
    file_bytes: bytes,
    filename: str,
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
    min_dim: int = MIN_INPUT_DIMENSION,
    max_dim: int = MAX_INPUT_DIMENSION,
) -> Image.Image:
    """Validate uploaded bytes and return a properly oriented Pillow Image."""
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

    if image.mode in ("P", "PA", "LA"):
        image = image.convert("RGBA")
    elif image.mode not in ("RGB", "RGBA", "L"):
        image = image.convert("RGB")

    return image


def _run_onnx_tiled(
    rgb_np: np.ndarray,
    session: Any,
    scale: int = 4,
    tile_size: int = DEFAULT_ONNX_TILE_SIZE,
    tile_pad: int = DEFAULT_ONNX_TILE_PAD,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> np.ndarray:
    """Run an NCHW float32 [0, 1] ONNX super-resolution model with seamless tiling.

    Tiling prevents CPU RAM spikes on larger images while tile_pad eliminates
    boundary artifacts between neighboring tiles.
    """
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    height, width = rgb_np.shape[:2]

    # Single-pass inference when the image fits cleanly in one tile
    if height <= tile_size and width <= tile_size:
        if progress_callback:
            progress_callback(0.15, "Running Real-ESRGAN neural network on CPU...")
        inp = (rgb_np.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        out = session.run([output_name], {input_name: inp})[0][0]
        out_rgb = np.clip(out.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
        if progress_callback:
            progress_callback(1.0, "Super-resolution complete.")
        return out_rgb

    # Overlapping tile-based inference for larger images
    out_canvas = np.zeros((height * scale, width * scale, 3), dtype=np.uint8)
    tiles_y = math.ceil(height / tile_size)
    tiles_x = math.ceil(width / tile_size)
    total_tiles = tiles_y * tiles_x
    done = 0

    for ty in range(tiles_y):
        for tx in range(tiles_x):
            y_start = ty * tile_size
            x_start = tx * tile_size
            y_end = min(y_start + tile_size, height)
            x_end = min(x_start + tile_size, width)

            # Expand tile with overlap padding clamped to image bounds
            pad_y_start = max(y_start - tile_pad, 0)
            pad_x_start = max(x_start - tile_pad, 0)
            pad_y_end = min(y_end + tile_pad, height)
            pad_x_end = min(x_end + tile_pad, width)

            tile_rgb = rgb_np[pad_y_start:pad_y_end, pad_x_start:pad_x_end]
            inp = (tile_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            tile_out = session.run([output_name], {input_name: inp})[0][0]
            tile_out_rgb = np.clip(
                tile_out.transpose(1, 2, 0) * 255.0, 0, 255
            ).astype(np.uint8)

            # Crop away overlap padding and stitch into final output canvas
            crop_top = (y_start - pad_y_start) * scale
            crop_left = (x_start - pad_x_start) * scale
            crop_bottom = crop_top + (y_end - y_start) * scale
            crop_right = crop_left + (x_end - x_start) * scale

            out_canvas[
                y_start * scale : y_end * scale,
                x_start * scale : x_end * scale,
            ] = tile_out_rgb[crop_top:crop_bottom, crop_left:crop_right]

            done += 1
            if progress_callback:
                progress_callback(
                    done / total_tiles,
                    f"Enhancing image tile {done} of {total_tiles} on CPU...",
                )

    return out_canvas


def enhance_image(
    pil_image: Image.Image,
    model: Any,
    scale: int = 4,
    backend: str = "opencv_dnn",
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[Image.Image, float]:
    """Run genuine deep-learning 4x super-resolution on a Pillow Image.

    Supports both 'onnx' (Real-ESRGAN) and 'opencv_dnn' (LapSRN, EDSR, ESPCN,
    FSRCNN) backends. Preserves RGBA transparency and L grayscale modes.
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

    start_time = time.perf_counter()

    if backend == "onnx":
        rgb_output = _run_onnx_tiled(
            rgb_np,
            model,
            scale=scale,
            progress_callback=progress_callback,
        )
    else:
        bgr_input = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        bgr_output = model.upsample(bgr_input)
        if bgr_output is None or bgr_output.size == 0:
            raise RuntimeError("The super-resolution model returned an empty output.")
        rgb_output = cv2.cvtColor(bgr_output, cv2.COLOR_BGR2RGB)
        rgb_output = np.clip(rgb_output, 0, 255).astype(np.uint8)

    inference_seconds = time.perf_counter() - start_time

    if rgb_output is None or rgb_output.size == 0:
        raise RuntimeError("The super-resolution model returned an empty output.")

    if original_mode == "RGBA" and alpha_channel is not None:
        out_h, out_w = rgb_output.shape[:2]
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


def measure_sharpness(pil_image: Image.Image) -> float:
    """Compute image sharpness via Laplacian variance (higher = sharper edges)."""
    rgb_np = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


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

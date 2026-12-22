"""Face detection, 5-point landmark alignment, and GFPGAN v1.4 restoration.

Uses OpenCV's lightweight YuNet detector (0.22 MB) to locate faces (including
tilted close-up portraits) and GFPGAN v1.4 (ONNX Runtime CPU) to reconstruct
sharp, photorealistic facial details blended seamlessly onto the 4x image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

# Standard FFHQ 512x512 5-point landmark template (image x-order:
# viewer-left eye, viewer-right eye, nose tip, viewer-left mouth, viewer-right mouth)
FFHQ_TEMPLATE_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def _detect_faces_yunet(
    img_bgr: np.ndarray,
    yunet_model_path: Path,
    score_threshold: float = 0.55,
    det_size: int = 320,
) -> list[tuple[np.ndarray, float]]:
    """Detect faces and 5 landmarks using YuNet on a padded, scaled frame.

    Scaling and padding places both small group faces and tight close-up
    portraits squarely inside YuNet's optimal detection range.
    """
    h, w = img_bgr.shape[:2]
    scale_f = det_size / max(w, h)
    scaled_w = max(int(round(w * scale_f)), 32)
    scaled_h = max(int(round(h * scale_f)), 32)
    scaled = cv2.resize(img_bgr, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)

    pad = int(det_size * 0.25)
    padded = cv2.copyMakeBorder(
        scaled, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(24, 24, 24)
    )

    detector = cv2.FaceDetectorYN.create(
        model=str(yunet_model_path),
        config="",
        input_size=(padded.shape[1], padded.shape[0]),
        score_threshold=score_threshold,
        nms_threshold=0.3,
        top_k=5000,
    )
    _, raw_faces = detector.detect(padded)

    if raw_faces is None or len(raw_faces) == 0:
        # Retry once at a slightly lower threshold with replicate border for extreme crops
        padded_rep = cv2.copyMakeBorder(
            scaled, pad, pad, pad, pad, cv2.BORDER_REPLICATE
        )
        detector.setScoreThreshold(max(score_threshold - 0.15, 0.35))
        _, raw_faces = detector.detect(padded_rep)

    if raw_faces is None or len(raw_faces) == 0:
        return []

    detections: list[tuple[np.ndarray, float]] = []
    # Sort highest confidence first
    order = np.argsort(-raw_faces[:, 14])
    for idx in order:
        row = raw_faces[idx]
        score = float(row[14])
        pts = row[4:14].reshape(5, 2).astype(np.float32)
        pts = (pts - pad) / scale_f
        # Basic sanity check: eye distance must be positive and non-degenerate
        eye_dist = float(np.linalg.norm(pts[1] - pts[0]))
        if eye_dist < 8.0:
            continue
        detections.append((pts, score))

    return detections


def _build_feathered_face_mask(size: int = 512) -> np.ndarray:
    """Create a smooth elliptical blending mask to avoid visible crop seams."""
    mask = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(
        mask,
        center=(size // 2, int(size * 0.51)),
        axes=(int(size * 0.40), int(size * 0.43)),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=1.0,
        thickness=-1,
    )
    mask = cv2.GaussianBlur(mask, (55, 55), 20)
    return np.clip(mask, 0.0, 1.0)


def restore_faces_gfpgan(
    pil_image: Image.Image,
    yunet_model_path: Path,
    gfpgan_session: Any = None,
    gfpgan_loader: Optional[Callable[[], Any]] = None,
    strength: float = 0.90,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[Image.Image, int]:
    """Restore detected faces in an upscaled RGB/RGBA/L image via GFPGAN v1.4.

    Detects faces with YuNet FIRST so GFPGAN is only loaded when at least one
    face exists. If ``gfpgan_loader`` is provided, the session is created
    lazily and released right after inference to keep RAM usage minimal.
    """
    import gc

    original_mode = pil_image.mode
    alpha_channel: np.ndarray | None = None

    if original_mode == "RGBA":
        rgba_np = np.array(pil_image)
        rgb_np = rgba_np[:, :, :3]
        alpha_channel = rgba_np[:, :, 3]
    elif original_mode == "L":
        rgb_np = cv2.cvtColor(np.array(pil_image), cv2.COLOR_GRAY2RGB)
    else:
        rgb_np = np.array(pil_image.convert("RGB"))

    img_bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]

    if progress_callback:
        progress_callback(0.75, "Detecting faces with YuNet...")

    detections = _detect_faces_yunet(img_bgr, yunet_model_path)
    if not detections:
        return pil_image, 0

    owns_session = False
    active_session = gfpgan_session
    if active_session is None:
        if gfpgan_loader is None:
            raise ValueError("Either gfpgan_session or gfpgan_loader must be provided.")
        if progress_callback:
            progress_callback(0.77, "Loading GFPGAN v1.4 face restoration model...")
        active_session = gfpgan_loader()
        owns_session = True

    try:
        input_name = active_session.get_inputs()[0].name
        output_name = active_session.get_outputs()[0].name
        base_mask = _build_feathered_face_mask(512) * float(np.clip(strength, 0.0, 1.0))

        canvas_bgr = img_bgr.astype(np.float32)
        total_faces = len(detections)

        for i, (src_pts, _score) in enumerate(detections):
            if progress_callback:
                frac = 0.78 + 0.20 * ((i + 1) / total_faces)
                progress_callback(
                    frac,
                    f"Restoring HD facial detail ({i + 1}/{total_faces}) with GFPGAN v1.4...",
                )

            affine_m, _ = cv2.estimateAffinePartial2D(
                src_pts, FFHQ_TEMPLATE_512, method=cv2.LMEDS
            )
            if affine_m is None:
                continue

            inv_m = cv2.invertAffineTransform(affine_m)
            # BORDER_REPLICATE avoids mirrored upside-down eye artifacts near top edge
            aligned_bgr = cv2.warpAffine(
                img_bgr,
                affine_m,
                (512, 512),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
            inp = (aligned_rgb.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, ...]

            out = active_session.run([output_name], {input_name: inp})[0][0]
            restored_rgb = np.clip((out.transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(
                np.uint8
            )
            restored_bgr = cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2BGR)

            warped_face = cv2.warpAffine(
                restored_bgr,
                inv_m,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
            )
            warped_mask = cv2.warpAffine(
                base_mask,
                inv_m,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            warped_mask = np.clip(warped_mask, 0.0, 1.0)[..., None]

            canvas_bgr = warped_face.astype(np.float32) * warped_mask + canvas_bgr * (
                1.0 - warped_mask
            )
    finally:
        if owns_session:
            del active_session
            gc.collect()

    out_rgb = cv2.cvtColor(np.clip(canvas_bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)

    if original_mode == "RGBA" and alpha_channel is not None:
        result_pil = Image.fromarray(np.dstack([out_rgb, alpha_channel]), mode="RGBA")
    elif original_mode == "L":
        result_pil = Image.fromarray(cv2.cvtColor(out_rgb, cv2.COLOR_RGB2GRAY), mode="L")
    else:
        result_pil = Image.fromarray(out_rgb, mode="RGB")

    return result_pil, total_faces

"""Enhancement of Low-Resolution Images Using Deep Learning.

A classic, CPU-friendly Streamlit web application that performs genuine 4x
single-image super-resolution and optional HD face restoration using:
- Real-ESRGAN x4plus + GFPGAN v1.4 + YuNet (two-stage studio-grade pipeline)
- Real-ESRGAN ONNX models (blind real-world SR that removes blur & artifacts)
- OpenCV DNN SuperRes CNN models (LapSRN, EDSR, ESPCN, FSRCNN baselines)
"""

from __future__ import annotations

import gc
import hashlib
import time
from pathlib import Path
from typing import Optional

import streamlit as st

from models import (
    MODEL_REGISTRY,
    download_model_weights,
    get_aux_path,
    is_model_downloaded,
    load_gfpgan_session,
    load_superres_model,
)
from utils import (
    MAX_FILE_SIZE_MB,
    MAX_INPUT_DIMENSION,
    MIN_INPUT_DIMENSION,
    bicubic_upscale,
    enhance_image,
    format_file_size,
    get_image_stats,
    image_to_png_bytes,
    measure_sharpness,
    restore_faces_gfpgan,
    validate_and_load_image,
)

SAMPLE_DIR = Path(__file__).resolve().parent / "sample_images"
DEFAULT_MODEL_KEY = "realesrgan_gfpgan_x4"
HEAVY_MODEL_WARN_PX = 384


# ---------------------------------------------------------------------------
# Page configuration & classic academic styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Image Super-Resolution (4x) | Deep Learning",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply minimal, classic, professional CSS styling."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 2rem;
                padding-bottom: 2.5rem;
                max-width: 1200px;
            }
            .app-header {
                border-bottom: 2px solid #1f4e79;
                padding-bottom: 0.9rem;
                margin-bottom: 1.5rem;
            }
            .app-kicker {
                font-size: 0.78rem;
                font-weight: 600;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: #1f4e79;
                margin-bottom: 0.25rem;
            }
            .app-title {
                font-size: 2rem;
                font-weight: 700;
                color: #102a43;
                margin: 0;
                line-height: 1.2;
            }
            .app-subtitle {
                font-size: 1rem;
                color: #486581;
                margin-top: 0.45rem;
                margin-bottom: 0;
            }
            .info-card {
                background-color: #ffffff;
                border: 1px solid #d9e2ec;
                border-radius: 6px;
                padding: 1rem 1.15rem;
                margin-top: 0.5rem;
                margin-bottom: 1rem;
            }
            .metric-card {
                background-color: #ffffff;
                border: 1px solid #d9e2ec;
                border-left: 4px solid #1f4e79;
                border-radius: 4px;
                padding: 0.75rem 1rem;
            }
            .metric-label {
                font-size: 0.73rem;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #627d98;
                font-weight: 600;
            }
            .metric-value {
                font-size: 1.18rem;
                font-weight: 700;
                color: #102a43;
                margin-top: 0.15rem;
            }
            .metric-note {
                font-size: 0.76rem;
                color: #627d98;
                margin-top: 0.1rem;
            }
            .image-panel-title {
                font-size: 0.95rem;
                font-weight: 700;
                color: #102a43;
                padding-bottom: 0.35rem;
                border-bottom: 1px solid #d9e2ec;
                margin-bottom: 0.6rem;
            }
            .footer-note {
                margin-top: 2.5rem;
                padding-top: 0.85rem;
                border-top: 1px solid #d9e2ec;
                font-size: 0.82rem;
                color: #627d98;
                text-align: center;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_opencv_model(model_key: str):
    """Cache lightweight OpenCV DNN models (tiny RAM footprint)."""
    return load_superres_model(model_key)


def get_available_sample_images() -> list[Path]:
    """List valid JPG/JPEG/PNG sample images bundled in sample_images/."""
    if not SAMPLE_DIR.exists():
        return []
    supported = {".jpg", ".jpeg", ".png"}
    return sorted(
        path
        for path in SAMPLE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in supported
    )


def ensure_model_ready(model_key: str) -> bool:
    """Download model weights with a live progress bar if not cached locally."""
    if is_model_downloaded(model_key):
        return True

    config = MODEL_REGISTRY[model_key]
    progress_bar = st.progress(0.0, text=f"Preparing {config.filename}...")
    try:
        def _on_progress(fraction: float, message: str) -> None:
            progress_bar.progress(fraction, text=message)

        download_model_weights(model_key, progress_callback=_on_progress)
        progress_bar.empty()
        return True
    except Exception as exc:
        progress_bar.empty()
        st.error(str(exc))
        return False


def render_metric_card(label: str, value: str, note: str = "") -> None:
    """Render a crisp bordered summary metric card."""
    note_html = f'<div class="metric-note">{note}</div>' if note else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Display the classic project header."""
    st.markdown(
        """
        <div class="app-header">
            <div class="app-kicker">Final-Year Major Project &middot; Computer Vision &amp; Deep Learning</div>
            <h1 class="app-title">Enhancement of Low-Resolution Images Using Deep Learning</h1>
            <p class="app-subtitle">
                Upload a low-resolution or blurry JPG, JPEG, or PNG image and restore it by
                4&times; using genuine pretrained deep-learning models (Real-ESRGAN + GFPGAN v1.4) on CPU.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, float, bool, Optional[Path]]:
    """Build the sidebar controls and return user selections."""
    with st.sidebar:
        st.header("Configuration")

        model_keys = list(MODEL_REGISTRY.keys())
        default_index = model_keys.index(DEFAULT_MODEL_KEY)
        selected_model_key = st.selectbox(
            "Pretrained Deep-Learning Model",
            options=model_keys,
            index=default_index,
            format_func=lambda key: MODEL_REGISTRY[key].display_name,
            help=(
                "For blurry portraits & photos, use Real-ESRGAN x4plus + GFPGAN v1.4 "
                "(Ultra HD). For non-face images or lighter cloud deployments, choose "
                "Real-ESRGAN x4plus or General x4v3."
            ),
        )

        config = MODEL_REGISTRY[selected_model_key]
        face_strength = 0.90
        if config.backend == "onnx_gfpgan":
            face_strength = st.slider(
                "Face Restoration Strength (GFPGAN)",
                min_value=0.50,
                max_value=1.00,
                value=0.90,
                step=0.05,
                help=(
                    "Controls how strongly GFPGAN v1.4's restored HD face is blended "
                    "over the Real-ESRGAN x4plus base. Lower values preserve more original softness."
                ),
            )

        downloaded = is_model_downloaded(selected_model_key)
        status_text = "Downloaded locally" if downloaded else "Will auto-download on run"
        runtime_label = (
            "ONNX Runtime + YuNet (CPU)"
            if config.backend == "onnx_gfpgan"
            else ("ONNX Runtime (CPU)" if config.backend == "onnx" else "OpenCV DNN (CPU)")
        )

        st.markdown(
            f"""
            <div class="info-card">
                <strong>Model Details</strong><br>
                <span style="font-size:0.85rem; color:#334e68;">
                <b>Type:</b> {config.category}<br>
                <b>Runtime:</b> {runtime_label}<br>
                <b>Paper:</b> {config.paper_ref}<br>
                <b>Scale Factor:</b> {config.scale}&times;<br>
                <b>Speed (CPU):</b> {config.speed_label}<br>
                <b>Quality:</b> {config.quality_label}<br>
                <b>Weights Size:</b> {config.approx_size_label}<br>
                <b>Status:</b> {status_text}
                </span>
                <p style="font-size:0.82rem; color:#486581; margin:0.6rem 0 0 0;">
                {config.description}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        show_bicubic = st.checkbox(
            "Show bicubic baseline comparison",
            value=False,
            help=(
                "Displays standard bicubic interpolation alongside the deep-learning "
                "output for visual comparison. The downloaded image is always the "
                "deep-learning result."
            ),
        )

        st.divider()
        st.subheader("Sample Images")
        samples = get_available_sample_images()
        selected_sample: Optional[Path] = None
        if samples:
            sample_options = [None] + samples
            selected_sample = st.selectbox(
                "Or try a bundled sample image",
                options=sample_options,
                index=0,
                format_func=lambda path: "— None (use my upload) —" if path is None else path.name,
                help="Useful for quick testing if you do not have a low-res image ready.",
            )
        else:
            st.caption("No bundled images found in `sample_images/`.")

        st.divider()
        st.subheader("Input Guidelines")
        st.caption(
            f"- **Formats:** JPG, JPEG, PNG\n"
            f"- **Max file size:** {MAX_FILE_SIZE_MB} MB\n"
            f"- **Dimensions:** {MIN_INPUT_DIMENSION}×{MIN_INPUT_DIMENSION} px "
            f"to {MAX_INPUT_DIMENSION}×{MAX_INPUT_DIMENSION} px\n"
            f"- **Blurry portraits?** Keep **Real-ESRGAN + GFPGAN v1.4** selected.\n"
            f"- **Streamlit Cloud free tier:** Switch to **Real-ESRGAN x4plus** (64 MB) "
            f"or **General x4v3** (4.6 MB) if RAM is limited."
        )

    return selected_model_key, face_strength, show_bicubic, selected_sample


def render_model_comparison_expander() -> None:
    """Display a concise technical table comparing the supported models."""
    with st.expander("Technical Details: Supported 4x Super-Resolution Models"):
        rows = [
            {
                "Model": cfg.display_name,
                "Category": cfg.category,
                "Backend": (
                    "ONNX + YuNet"
                    if cfg.backend == "onnx_gfpgan"
                    else ("ONNX Runtime" if cfg.backend == "onnx" else "OpenCV DNN")
                ),
                "Size": cfg.approx_size_label,
                "CPU Speed": cfg.speed_label,
                "Quality": cfg.quality_label,
                "Reference": cfg.paper_ref,
            }
            for cfg in MODEL_REGISTRY.values()
        ]
        st.table(rows)
        st.caption(
            "Pipeline explanation: Classic CNNs (LapSRN, EDSR, ESPCN, FSRCNN) preserve blur on "
            "real-world photos because they were trained on clean bicubic pairs. Real-ESRGAN x4plus "
            "removes general blur/JPEG noise and sharpens edges. Adding GFPGAN v1.4 restores "
            "photorealistic eyes, eyelashes, eyebrows, lips, and skin detail on detected faces."
        )


def main() -> None:
    """Run the Streamlit application."""
    inject_custom_css()
    render_header()

    selected_model_key, face_strength, show_bicubic, selected_sample = render_sidebar()
    model_config = MODEL_REGISTRY[selected_model_key]

    st.subheader("1. Upload Low-Resolution Image")
    uploaded_file = st.file_uploader(
        "Choose a JPG, JPEG, or PNG image to enhance by 4x",
        type=["jpg", "jpeg", "png"],
        help=(
            f"Supported formats: JPG, JPEG, PNG. Max size {MAX_FILE_SIZE_MB} MB. "
            f"Allowed dimensions: {MIN_INPUT_DIMENSION}–{MAX_INPUT_DIMENSION} px per side."
        ),
    )

    source_bytes: Optional[bytes] = None
    source_name: Optional[str] = None
    source_label: str = ""

    if uploaded_file is not None:
        source_bytes = uploaded_file.getvalue()
        source_name = uploaded_file.name
        source_label = "Uploaded image"
    elif selected_sample is not None:
        try:
            source_bytes = selected_sample.read_bytes()
            source_name = selected_sample.name
            source_label = "Sample image"
        except OSError as exc:
            st.error(f"Could not read sample image '{selected_sample.name}': {exc}")
            return

    if source_bytes is None or source_name is None:
        st.markdown(
            """
            <div class="info-card">
                <strong>Getting Started</strong>
                <ol style="margin:0.45rem 0 0.1rem 0; color:#334e68; font-size:0.93rem;">
                    <li>Upload a low-resolution JPG, JPEG, or PNG image above (or pick a sample image from the sidebar).</li>
                    <li>Keep <b>Real-ESRGAN x4plus + GFPGAN v1.4</b> selected for Ultra HD portraits &amp; photos.</li>
                    <li>Click <b>Enhance Image (4&times;)</b> to run enhancement on CPU and download the PNG result.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_model_comparison_expander()
        st.markdown(
            '<div class="footer-note">Built with Python, Streamlit, ONNX Runtime '
            "(Real-ESRGAN &amp; GFPGAN v1.4), OpenCV, NumPy, and Pillow &middot; "
            "Genuine 4&times; Deep-Learning CPU Inference</div>",
            unsafe_allow_html=True,
        )
        return

    try:
        original_image = validate_and_load_image(source_bytes, source_name)
    except ValueError as exc:
        st.error(f"Input validation failed: {exc}")
        render_model_comparison_expander()
        return

    orig_stats = get_image_stats(original_image)
    input_size_str = format_file_size(len(source_bytes))
    expected_w = orig_stats["width"] * model_config.scale
    expected_h = orig_stats["height"] * model_config.scale

    image_hash = hashlib.sha256(source_bytes).hexdigest()[:16]
    strength_tag = f":{face_strength:.2f}" if model_config.backend == "onnx_gfpgan" else ""
    run_key = f"{image_hash}:{selected_model_key}{strength_tag}"

    # Release stale high-res image buffers immediately when user changes input/model
    prev_stored = st.session_state.get("last_result")
    if prev_stored is not None and prev_stored.get("run_key") != run_key:
        st.session_state.pop("last_result", None)
        del prev_stored
        gc.collect()

    st.info(
        f"**{source_label}:** `{source_name}` &nbsp;|&nbsp; "
        f"**Input dimensions:** {orig_stats['dimensions_label']} ({orig_stats['mode']}, {input_size_str}) &nbsp;|&nbsp; "
        f"**Target 4× output:** {expected_w} × {expected_h} px"
    )

    if (
        selected_model_key in ("realesrgan_gfpgan_x4", "realesrgan_x4plus", "edsr_x4")
        and max(orig_stats["width"], orig_stats["height"]) > HEAVY_MODEL_WARN_PX
    ):
        st.warning(
            f"**{model_config.display_name}** is a deep pipeline and may take longer on CPU "
            f"for a {orig_stats['dimensions_label']} image. Automatic tiling keeps memory safe, "
            f"or you can choose **Real-ESRGAN General x4v3** for faster results."
        )

    if model_config.backend == "opencv_dnn":
        st.caption(
            "Tip: Classic CNN models (`LapSRN`, `EDSR`, `ESPCN`, `FSRCNN`) preserve existing blur "
            "on real-world photos. Switch to **Real-ESRGAN x4plus + GFPGAN v1.4** for Ultra HD clarity."
        )

    col_btn, col_note = st.columns([1.2, 3.8])
    with col_btn:
        enhance_clicked = st.button(
            "Enhance Image (4×)",
            type="primary",
            width="stretch",
        )
    with col_note:
        st.caption(
            f"Selected model: **{model_config.display_name}** ({model_config.paper_ref}). "
            "Inference measures neural-network execution time on CPU."
        )

    if enhance_clicked:
        if ensure_model_ready(selected_model_key):
            inf_progress = None
            try:
                is_onnx = model_config.backend in ("onnx", "onnx_gfpgan")
                if is_onnx:
                    inf_progress = st.progress(0.0, text=f"Loading {model_config.filename}...")

                with st.spinner(
                    f"Enhancing image (4×) with {model_config.display_name} on CPU..."
                ):
                    def _on_infer_progress(fraction: float, message: str) -> None:
                        if inf_progress is not None:
                            scaled_f = (
                                fraction * 0.72
                                if model_config.backend == "onnx_gfpgan" and fraction <= 1.0
                                else fraction
                            )
                            inf_progress.progress(min(scaled_f, 1.0), text=message)

                    # Load ONNX models transiently and free immediately after each stage
                    # so peak RAM stays well below container limits across multiple uploads.
                    if is_onnx:
                        loaded_model = load_superres_model(selected_model_key)
                    else:
                        loaded_model = get_cached_opencv_model(selected_model_key)

                    sr_backend = "onnx" if is_onnx else "opencv_dnn"
                    try:
                        enhanced_image, sr_seconds = enhance_image(
                            original_image,
                            loaded_model,
                            scale=model_config.scale,
                            backend=sr_backend,
                            progress_callback=_on_infer_progress if inf_progress is not None else None,
                        )
                    finally:
                        if is_onnx:
                            del loaded_model
                            gc.collect()

                    faces_restored = 0
                    gfp_seconds = 0.0
                    if model_config.backend == "onnx_gfpgan":
                        t_gfp = time.perf_counter()

                        def _on_face_progress(fraction: float, message: str) -> None:
                            if inf_progress is not None:
                                inf_progress.progress(min(fraction, 1.0), text=message)

                        # YuNet checks for faces FIRST; GFPGAN only loads if a face exists
                        # and is immediately released when done.
                        enhanced_image, faces_restored = restore_faces_gfpgan(
                            enhanced_image,
                            get_aux_path("yunet"),
                            gfpgan_session=None,
                            gfpgan_loader=load_gfpgan_session,
                            strength=face_strength,
                            progress_callback=_on_face_progress,
                        )
                        gfp_seconds = time.perf_counter() - t_gfp

                    total_seconds = sr_seconds + gfp_seconds
                    bicubic_baseline = bicubic_upscale(original_image, scale=model_config.scale)
                    baseline_sharpness = measure_sharpness(bicubic_baseline)
                    del bicubic_baseline
                    enhanced_sharpness = measure_sharpness(enhanced_image)
                    png_bytes = image_to_png_bytes(enhanced_image)
                    gc.collect()

                if inf_progress is not None:
                    inf_progress.empty()

                st.session_state["last_result"] = {
                    "run_key": run_key,
                    "source_name": source_name,
                    "model_name": model_config.display_name,
                    "model_key": selected_model_key,
                    "enhanced_image": enhanced_image,
                    "orig_stats": orig_stats,
                    "enh_stats": get_image_stats(enhanced_image),
                    "baseline_sharpness": baseline_sharpness,
                    "enhanced_sharpness": enhanced_sharpness,
                    "faces_restored": faces_restored,
                    "input_size_str": input_size_str,
                    "output_png_bytes": png_bytes,
                    "inference_seconds": total_seconds,
                }
            except Exception as exc:
                if inf_progress is not None:
                    inf_progress.empty()
                st.error(f"Enhancement failed: {exc}")
                return

    stored = st.session_state.get("last_result")
    has_current_result = stored is not None and stored.get("run_key") == run_key

    st.subheader("2. Results Comparison")

    if has_current_result:
        enh_image = stored["enhanced_image"]
        enh_stats = stored["enh_stats"]
        inference_seconds = stored["inference_seconds"]
        output_png_bytes = stored["output_png_bytes"]
        output_size_str = format_file_size(len(output_png_bytes))
        base_sharp = stored["baseline_sharpness"]
        enh_sharp = stored["enhanced_sharpness"]
        sharp_ratio = (enh_sharp / base_sharp) if base_sharp > 1e-6 else 1.0
        faces_restored = stored.get("faces_restored", 0)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card(
                "Original Dimensions",
                orig_stats["dimensions_label"],
                f"{orig_stats['megapixels']:.2f} MP · {input_size_str}",
            )
        with m2:
            render_metric_card(
                "Enhanced Dimensions",
                enh_stats["dimensions_label"],
                f"{enh_stats['megapixels']:.2f} MP · {output_size_str} (4×)",
            )
        with m3:
            render_metric_card(
                "Edge Sharpness",
                f"{enh_sharp:.1f} vs {base_sharp:.1f}",
                f"{sharp_ratio:.1f}× sharper than bicubic",
            )
        with m4:
            note_text = (
                f"{faces_restored} face(s) restored · CPU"
                if stored["model_key"] == "realesrgan_gfpgan_x4"
                else "CPU execution time"
            )
            render_metric_card(
                "Inference Time",
                f"{inference_seconds:.2f} s",
                note_text,
            )

        st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

        left_col, right_col = st.columns(2, gap="medium")
        with left_col:
            st.markdown(
                '<div class="image-panel-title">Original Image (Low Resolution)</div>',
                unsafe_allow_html=True,
            )
            st.image(
                original_image,
                caption=(
                    f"Original: {orig_stats['dimensions_label']} | "
                    f"Mode: {orig_stats['mode']} | Size: {input_size_str}"
                ),
                width="stretch",
            )

        with right_col:
            st.markdown(
                '<div class="image-panel-title">Enhanced Image (4× Deep Learning)</div>',
                unsafe_allow_html=True,
            )
            face_info = f" | Faces Restored: {faces_restored}" if faces_restored > 0 else ""
            st.image(
                enh_image,
                caption=(
                    f"Enhanced: {enh_stats['dimensions_label']} | "
                    f"Model: {stored['model_name']}{face_info} | PNG: {output_size_str}"
                ),
                width="stretch",
            )

        if show_bicubic:
            st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
            with st.expander("Classical Baseline Comparison: Bicubic vs. Deep Learning", expanded=True):
                bicubic_img = bicubic_upscale(original_image, scale=model_config.scale)
                b_col, d_col = st.columns(2, gap="medium")
                with b_col:
                    st.image(
                        bicubic_img,
                        caption=(
                            f"Bicubic Baseline ({enh_stats['dimensions_label']}) "
                            f"| Sharpness: {base_sharp:.1f}"
                        ),
                        width="stretch",
                    )
                with d_col:
                    st.image(
                        enh_image,
                        caption=(
                            f"Deep Learning — {stored['model_name']} "
                            f"| Sharpness: {enh_sharp:.1f}"
                        ),
                        width="stretch",
                    )
                st.caption(
                    "Note: Sharpness is measured by Laplacian variance at the same output resolution "
                    "(higher = crisper edges). Bicubic interpolation is shown strictly as a baseline."
                )

        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        stem = Path(source_name).stem
        download_filename = f"{stem}_{selected_model_key}_enhanced.png"

        st.download_button(
            label="Download Enhanced Image (PNG)",
            data=output_png_bytes,
            file_name=download_filename,
            mime="image/png",
            type="primary",
        )
        face_msg = (
            f" and restored **{faces_restored} face(s)** with GFPGAN v1.4"
            if faces_restored > 0
            else ""
        )
        st.success(
            f"Enhancement complete in **{inference_seconds:.2f} seconds** — "
            f"upscaled from **{orig_stats['dimensions_label']}** to "
            f"**{enh_stats['dimensions_label']}**{face_msg} "
            f"({sharp_ratio:.1f}× sharper edges than bicubic)."
        )
    else:
        left_col, right_col = st.columns(2, gap="medium")
        with left_col:
            st.markdown(
                '<div class="image-panel-title">Original Image (Low Resolution)</div>',
                unsafe_allow_html=True,
            )
            st.image(
                original_image,
                caption=(
                    f"Original: {orig_stats['dimensions_label']} | "
                    f"Mode: {orig_stats['mode']} | Size: {input_size_str}"
                ),
                width="stretch",
            )
        with right_col:
            st.markdown(
                '<div class="image-panel-title">Enhanced Image (4× Deep Learning)</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="info-card" style="min-height:220px; display:flex; align-items:center; justify-content:center; text-align:center;">
                    <div>
                        <p style="font-weight:600; color:#102a43; margin-bottom:0.3rem;">
                            Ready to enhance by 4&times;
                        </p>
                        <p style="color:#627d98; font-size:0.9rem; margin:0;">
                            Click <b>Enhance Image (4&times;)</b> above to generate a
                            <b>{expected_w} &times; {expected_h} px</b> image using
                            <b>{model_config.display_name}</b>.
                        </p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_model_comparison_expander()
    st.markdown(
        '<div class="footer-note">Built with Python, Streamlit, ONNX Runtime '
        "(Real-ESRGAN &amp; GFPGAN v1.4), OpenCV, NumPy, and Pillow &middot; "
        "Genuine 4&times; Deep-Learning CPU Inference</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

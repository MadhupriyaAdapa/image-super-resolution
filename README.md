# Enhancement of Low-Resolution Images Using Deep Learning

A complete, CPU-friendly **4× Image Super-Resolution & HD Face Restoration** web application built with **Python**, **Streamlit**, **ONNX Runtime (Real-ESRGAN + GFPGAN v1.4)**, **OpenCV (YuNet + DNN SuperRes)**, **NumPy**, and **Pillow** for a final-year major project.

---

## Key Features

- **Ultra HD Two-Stage Pipeline *(Default)*:**
  1. **Real-ESRGAN x4plus (4×)** — Removes blur/JPEG compression and sharpens hair, clothing, hands, text, and background across the full image.
  2. **GFPGAN v1.4 + OpenCV YuNet 5-Point Alignment** — Automatically detects faces (including tilted close-ups), restores photorealistic eyes, eyebrows, eyelashes, lips, and skin detail, and feather-blends seamlessly back into the 4× output.
- **Standalone Real-ESRGAN Models (ONNX Runtime, CPU):**
  - `Real-ESRGAN x4plus` (`64 MB`) — best for non-face photos & lower-RAM deployments (Streamlit Community Cloud free tier).
  - `Real-ESRGAN General x4v3` (`4.6 MB`) — compact & very fast blind super-resolution.
- **Classic CNN Baselines (OpenCV DNN SuperRes, CPU):**
  - `LapSRN`, `EDSR`, `ESPCN`, and `FSRCNN` — included for academic comparison against Real-ESRGAN, GFPGAN, and bicubic interpolation.
- **Seamless Tiled Inference** for ONNX models so larger images stay safe on CPU RAM.
- **Automatic Weight Downloading** with live progress bar and file-size validation.
- **Strict Validation, Transparency (`RGBA`) & Grayscale (`L`) Preservation, Side-by-Side Comparison, Sharpness Metric (Laplacian Variance), and Lossless PNG Download.**

---

## Verified Model Weight Sources

| Model | Backend | File | Size | Source |
| --- | --- | --- | --- | --- |
| Real-ESRGAN x4plus | ONNX Runtime | `real_esrgan_x4.onnx` | ~64.0 MB | [SceneWorks/real-esrgan-onnx](https://huggingface.co/SceneWorks/real-esrgan-onnx) |
| GFPGAN v1.4 | ONNX Runtime | `GFPGANv1.4.onnx` | ~324.5 MB | [Neus/GFPGANv1.4](https://huggingface.co/Neus/GFPGANv1.4) |
| YuNet Face Detector | OpenCV DNN | `face_detection_yunet_2023mar.onnx` | ~0.22 MB | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) |
| Real-ESRGAN General x4v3 | ONNX Runtime | `realesr-general-x4v3.onnx` | ~4.6 MB | [CoderViking/realesr-general-x4v3-onnx](https://huggingface.co/CoderViking/realesr-general-x4v3-onnx) |
| LapSRN (4×) | OpenCV DNN | `LapSRN_x4.pb` | ~2.6 MB | [fannymonori/TF-LapSRN](https://github.com/fannymonori/TF-LapSRN) |
| EDSR (4×) | OpenCV DNN | `EDSR_x4.pb` | ~36.8 MB | [Saafke/EDSR_Tensorflow](https://github.com/Saafke/EDSR_Tensorflow) |
| ESPCN (4×) | OpenCV DNN | `ESPCN_x4.pb` | ~98 KB | [fannymonori/TF-ESPCN](https://github.com/fannymonori/TF-ESPCN) |
| FSRCNN (4×) | OpenCV DNN | `FSRCNN_x4.pb` | ~41 KB | [Saafke/FSRCNN_Tensorflow](https://github.com/Saafke/FSRCNN_Tensorflow) |

---

## Project Structure

```text
Image-Super-Resolution/
├── app.py                   # Main Streamlit web application
├── requirements.txt         # Minimal CPU dependencies
├── README.md                # Documentation and deployment guide
├── .gitignore               # Ignores venv, caches, and downloaded .onnx/.pb weights
├── .streamlit/
│   └── config.toml          # Classic light theme & server upload config
├── models/
│   ├── __init__.py
│   ├── model_manager.py     # Unified ONNX + GFPGAN + OpenCV DNN loader & auto-downloader
│   └── weights/             # Auto-downloaded pretrained model weights
│       └── .gitkeep
├── utils/
│   ├── __init__.py
│   ├── image_utils.py       # Validation, tiled ONNX inference, OpenCV DNN, sharpness metric
│   └── face_restore.py      # YuNet 5-point detection/alignment & GFPGAN v1.4 restoration
└── sample_images/           # Low-resolution demo images for quick testing
    └── README.md
```

---

## Local Setup & Running

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Deploying to Streamlit Community Cloud

1. Push this project folder to GitHub (`.gitignore` excludes `.venv/` and `.onnx`/`.pb` weight files).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**, pick your repo/branch, set **Main file path** to `app.py`, and click **Deploy**.
3. **Memory note:** On Streamlit Community Cloud's free tier (~1 GB RAM), **Real-ESRGAN x4plus** (`64 MB`) and **Real-ESRGAN General x4v3** (`4.6 MB`) run comfortably. The full **Real-ESRGAN + GFPGAN v1.4** (`388.7 MB` total) pipeline is ideal locally and on higher-memory cloud instances.

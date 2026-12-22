# Enhancement of Low-Resolution Images Using Deep Learning

A complete, CPU-friendly **4× Image Super-Resolution** web application built with **Python**, **Streamlit**, **ONNX Runtime (Real-ESRGAN)**, **OpenCV DNN SuperRes**, **NumPy**, and **Pillow** for a final-year major project.

Unlike ordinary resizing (bicubic/bilinear interpolation) or PSNR-only CNNs that preserve existing blur, the default **Real-ESRGAN x4plus** model was trained specifically on real-world blur, noise, and JPEG compression to produce **genuinely sharper, clearer 4× images**.

---

## Features

- **Blind Real-World 4× Super-Resolution (ONNX Runtime, CPU-only):**
  - **Real-ESRGAN x4plus** *(Default — Best Clarity)*: 23-block RRDBNet GAN (Wang et al., ICCVW 2021).
  - **Real-ESRGAN General x4v3** *(Fast & Sharp)*: Compact SRVGGNetCompact model (4.6 MB) for rapid CPU enhancement.
- **Classic CNN Baselines (OpenCV DNN SuperRes, CPU-only):**
  - **LapSRN (4×)**, **EDSR (4×)**, **ESPCN (4×)**, and **FSRCNN (4×)** — great for academic comparison against Real-ESRGAN and bicubic interpolation.
- **Seamless Tiled Inference** for ONNX models so larger images do not exhaust CPU memory.
- **Automatic Weight Downloading** with progress display and file-size validation.
- **JPG, JPEG, and PNG Upload** with strict validation, EXIF orientation fix, and transparency (`RGBA`) / grayscale (`L`) preservation.
- **Side-by-Side Comparison** showing Original and Enhanced images, dimensions before/after, edge sharpness gain (Laplacian variance vs. bicubic at the same output resolution), and CPU inference time.
- **One-Click PNG Download** of the enhanced image.
- **Streamlit Community Cloud Ready** (no GPU, PyTorch, or `basicsr` required).

---

## Why Real-ESRGAN Looks Much Clearer Than LapSRN / EDSR on Blurry Photos

Classic CNN models (`LapSRN`, `EDSR`, `ESPCN`, `FSRCNN`) are trained only on **clean, sharp images** downsampled with bicubic interpolation using pixel L1/L2 loss. When given a **real blurry or JPEG-compressed photo**, they faithfully preserve and enlarge the blur.

**Real-ESRGAN** is trained with synthetic real-world degradations (blur, noise, compression artifacts) plus **perceptual and adversarial (GAN) loss**, so it removes blur and reconstructs sharp edges and crisp textures.

---

## Verified Model Weight Sources

| Model | Backend | File | Approx. Size | Verified Source |
| --- | --- | --- | --- | --- |
| Real-ESRGAN x4plus | ONNX Runtime | `real_esrgan_x4.onnx` | ~64.0 MB | [SceneWorks/real-esrgan-onnx](https://huggingface.co/SceneWorks/real-esrgan-onnx) |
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
├── requirements.txt         # Minimal CPU dependencies for local & Cloud deployment
├── README.md                # Project documentation and deployment guide
├── .gitignore               # Ignores venv, caches, and downloaded .onnx/.pb weights
├── .streamlit/
│   └── config.toml          # Classic light theme & server upload config
├── models/
│   ├── __init__.py
│   ├── model_manager.py     # Unified ONNX + OpenCV DNN model registry & auto-downloader
│   └── weights/             # Auto-downloaded pretrained model weights
│       └── .gitkeep
├── utils/
│   ├── __init__.py
│   └── image_utils.py       # Validation, tiled ONNX inference, OpenCV DNN wrapper, sharpness metric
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

> **Note:** `opencv-contrib-python-headless` is pinned to `<5.0.0` in `requirements.txt` because OpenCV 5.x breaks reading legacy `.pb` TensorFlow graphs in `cv2.dnn_superres`.

---

## Deploying to Streamlit Community Cloud

1. Push this project folder to GitHub (`.gitignore` excludes `.venv/` and large `.onnx` / `.pb` files).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Choose your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy**. Missing model weights download automatically the first time a model is run.

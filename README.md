# Enhancement of Low-Resolution Images Using Deep Learning

A complete, CPU-friendly **4× Image Super-Resolution** web application built with **Python**, **Streamlit**, **OpenCV DNN SuperRes**, **NumPy**, and **Pillow** for a final-year major project.

Unlike ordinary resizing (bicubic/bilinear interpolation), this application runs **genuine pretrained convolutional neural networks** on CPU to reconstruct sharper, higher-resolution images.

---

## Features

- **Genuine 4× Deep-Learning Super-Resolution** using official pretrained TensorFlow frozen graph (`.pb`) weights loaded via OpenCV's `dnn_superres` module:
  - **LapSRN (4×)** — *Default, balanced quality & CPU speed* (Lai et al., CVPR 2017)
  - **EDSR (4×)** — *Highest visual quality, slower on CPU* (Lim et al., CVPRW 2017)
  - **ESPCN (4×)** — *Fast sub-pixel CNN* (Shi et al., CVPR 2016)
  - **FSRCNN (4×)** — *Ultra-fast compact CNN* (Dong et al., ECCV 2016)
- **Automatic Weight Downloading** with progress display and file integrity checks.
- **JPG, JPEG, and PNG Upload** with format validation, file-size limit, EXIF orientation fix, and transparency (`RGBA`) / grayscale (`L`) preservation.
- **Side-by-Side Comparison** displaying Original and Enhanced images clearly.
- **Optional Bicubic Baseline Comparison** toggle for academic presentations and viva demos.
- **Detailed Metrics:** Original dimensions, enhanced 4× dimensions, megapixels, file sizes, scale factor, and exact CPU inference time.
- **One-Click PNG Download** of the enhanced image.
- **Built-in Sample Images** in `sample_images/` for quick testing.
- **Streamlit Community Cloud Ready** (uses `opencv-contrib-python-headless`, no GPU or PyTorch required).

---

## Project Structure

```text
Image-Super-Resolution/
├── app.py                   # Main Streamlit web application
├── requirements.txt         # Python dependencies for local & Cloud deployment
├── README.md                # Project documentation and setup guide
├── .gitignore               # Ignores venv, caches, and downloaded .pb weights
├── .streamlit/
│   └── config.toml          # Classic light theme & server upload config
├── models/
│   ├── __init__.py
│   ├── model_manager.py     # Model registry, auto-downloader, and OpenCV DNN loader
│   └── weights/             # Auto-downloaded pretrained .pb model weights
│       └── .gitkeep
├── utils/
│   ├── __init__.py
│   └── image_utils.py       # Validation, preprocessing, 4x inference, PNG export
└── sample_images/           # Low-resolution demo images for quick testing
    └── README.md
```

---

## How It Works (Beginner-Friendly Overview)

1. **Upload & Validation (`utils/image_utils.py`)**
   - Checks that the uploaded file has an allowed extension (`.jpg`, `.jpeg`, `.png`), is under **10 MB**, is a real uncorrupted image, and falls within **16×16 px to 1024×1024 px**.
   - Fixes rotated smartphone photos using EXIF metadata.
2. **Automatic Model Loading (`models/model_manager.py`)**
   - When you choose a model (for example, `LapSRN_x4.pb`), the app checks if the file exists in `models/weights/`.
   - If missing, it automatically downloads the verified weights from GitHub to a temporary file, verifies its size, and saves it safely.
3. **Deep-Learning 4× Inference (`utils/image_utils.py`)**
   - Converts the image from **Pillow (RGB)** to **OpenCV (BGR)** using **NumPy**.
   - Runs `sr_model.upsample(bgr_input)` strictly on the **CPU**.
   - Measures only the neural-network execution time using `time.perf_counter()`.
   - Converts the result back to Pillow (preserving transparency for RGBA PNGs and grayscale mode for L-mode images).
4. **Display & Download (`app.py`)**
   - Shows the original and enhanced images side by side, along with dimensions before/after, scale factor, and inference time.
   - Encodes the enhanced result as a lossless PNG for download.

---

## Verified Model Weight Sources

| Model | File | Approx. Size | Verified Source Repository |
| --- | --- | --- | --- |
| LapSRN (4×) | `LapSRN_x4.pb` | ~2.6 MB | [fannymonori/TF-LapSRN](https://github.com/fannymonori/TF-LapSRN) |
| EDSR (4×) | `EDSR_x4.pb` | ~36.8 MB | [Saafke/EDSR_Tensorflow](https://github.com/Saafke/EDSR_Tensorflow) |
| ESPCN (4×) | `ESPCN_x4.pb` | ~98 KB | [fannymonori/TF-ESPCN](https://github.com/fannymonori/TF-ESPCN) |
| FSRCNN (4×) | `FSRCNN_x4.pb` | ~41 KB | [Saafke/FSRCNN_Tensorflow](https://github.com/Saafke/FSRCNN_Tensorflow) |

---

## Local Setup & Running

### 1. Create and activate a virtual environment (recommended)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** Make sure you install `opencv-contrib-python-headless` (pinned to `<5.0.0` in `requirements.txt`), **not** plain `opencv-python` or OpenCV 5.x, because `cv2.dnn_superres` TensorFlow `.pb` frozen graphs require the OpenCV 4.x `contrib` module.

### 3. Run the web application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

---

## Deploying to Streamlit Community Cloud

1. Push this project folder to a public (or private) GitHub repository.
   - `.gitignore` excludes `models/weights/*.pb` so your repo stays small and clean; the app downloads weights automatically when a user runs a model for the first time.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, choose your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Cloud installs `requirements.txt` and starts your app automatically on CPU.

---

## Troubleshooting

- **"`cv2.dnn_superres` is not available":** Uninstall `opencv-python` and reinstall `opencv-contrib-python-headless` inside your active environment:
  ```bash
  pip uninstall -y opencv-python
  pip install -r requirements.txt
  ```
- **Model download failed:** Check your internet connection or download the `.pb` file manually from the verified GitHub repository above and place it inside `models/weights/`.
- **Slow inference with EDSR:** EDSR is a large residual network; on CPU, stick to smaller images (under ~350 px per side) or switch to **LapSRN**, **ESPCN**, or **FSRCNN**.

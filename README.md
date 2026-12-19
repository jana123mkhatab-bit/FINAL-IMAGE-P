# Unified Image & Video Forgery Detection System

A unified forensic analysis platform supporting both **Image Forgery Detection & Localization** and **Video Forgery Detection** through a single Streamlit application (`app.py`).

---

## System Overview

### 1. Image Forgery Detection (`image_app.py`, `forgery_models.py`, `ai_detector.py`)
- **Splicing & Copy-Move Localization:** SegFormer MiT-B2 with RGB + ELA + median-filter residual + Laplacian residual channels (`models/splicing_best.pt`, `models/copymove_best.pt`).
- **AI-Generated Image Check:** Community Forensics ViT-S/16 (`models/commfor-model-384.safetensors`) with 5 full-resolution crops, JPEG quantization-table grouping, and Fourier residual fusion (`models/ai_course_parts_v2.npz`).

### 2. Video Forgery Detection (`video_app.py`, `video_processing/`, `detection/`, `reporting/`, `evaluation/`)
- **AI / Face Manipulation (`detection/ai_face_manipulation.py`):** Regularized pretrained **EfficientNet-B0** fine-tuned on multi-compression FaceForensics++ `c23 + c40` across all 4 manipulation families (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`), exported to `models/face_forgery_efficientnet_b0.onnx` and paired with **OpenCV YuNet** (`models/face_detection_yunet_2023mar.onnx`) via `cv2.dnn` (runs locally with no PyTorch required).
- **Spatial Copy-Move (`detection/copy_move_detection.py`):** SIFT/ORB + RANSAC within-frame region and cross-frame repeated-segment matching.
- **Temporal Frame Manipulation (`detection/frame_manipulation.py`):** Pixel-diff + HSV histogram + dHash duplication, drop, and insertion detection with MAD floor and editorial hard-cut guard.

---

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use the **Detection Mode** selector in the left sidebar to switch between **Image Forgery Detection** and **Video Forgery Detection**.

### Run Video Forensics Unit Tests (`24 / 24` passing)
```bash
python -m unittest discover -s tests -v
```

---

## Video Forgery Benchmark Summary (Held-Out Unseen Identities)

| Detector / Split | n | ROC-AUC | Accuracy | Precision | Recall | FPR@high |
|---|---:|---:|---:|---:|---:|---:|
| **AI / Face (`EfficientNet-B0` ONNX + YuNet) — FF++ `c23` Decided** | 34/72 | **0.8915** *(all 72)* | **94.1%** | **92.0%** | **100.0%** | **8.3%** |
| **AI / Face — FF++ `c23` All 72 (`center = 0.345`)** | 72 | **0.8915** | **81.9%** | **81.8%** | **93.8%** | — |
| **AI / Face — FF++ `c40` (heavy comp) Decided** | 30/72 | **0.8550** *(all 72)* | **93.3%** | **100.0%** | **88.9%** | **0.0%** |
| **AI / Face — FF++ `c40` All 72** | 72 | **0.8550** | **77.8%** | **84.8%** | **81.2%** | — |
| **Copy-Move (`synthetic_controlled`)** | 20 | **0.9375** | **95.0%** | **100.0%** | **87.5%** | **0.0%** |
| **Frame Manipulation (`synthetic_controlled`)** | 20 | **0.9375** | **95.0%** | **100.0%** | **87.5%** | **0.0%** |

---

## Repository Layout

```text
├── app.py                              # Unified Streamlit entry point (Image + Video selector)
├── image_app.py                        # Image Forgery Detection UI
├── video_app.py                        # Video Forgery Detection UI
├── ai_detector.py                      # AI-generated image detector
├── forgery_models.py                   # Image splicing & copy-move SegFormer models
├── Image_Forgery_Detection.ipynb       # Image forgery training notebook
├── video_processing/                   # Video validation, metadata, frame extraction
├── detection/                          # Video copy-move, frame manipulation, AI/face detectors
├── reporting/                          # Evidence overlays, temporal plots, JSON/HTML reports
├── evaluation/                         # Splits, shortcut/robustness audits, benchmark scripts
├── models/                             # Image (.pt/.safetensors/.npz) + Video (.onnx/.json/.xml) models
├── samples/                            # Sample images folder
├── datasets/                           # Remote HTTP-Range streamer & manifest scripts
├── reports/                            # Saved benchmark evaluation summaries
└── tests/                              # Unit test suite (24 tests)
```

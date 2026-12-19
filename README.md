# Video Forgery Detection

A modular Video Forgery Detection system combining **classical spatial/temporal computer-vision detectors** (Copy-Move, Frame Manipulation) with a **regularized EfficientNet-B0 ONNX face-manipulation detector** (trained on FaceForensics++ `c23` and run locally via OpenCV `cv2.dnn` with no local PyTorch/TensorFlow runtime required).

## Scope & Overview

- **Spatial & Temporal Detectors:** Classical computer vision (`Copy-Move` via SIFT/ORB + RANSAC; `Frame Manipulation` via pixel diff, HSV histogram, and dHash).
- **AI / Face Manipulation Detector:** Regularized pretrained `EfficientNet-B0` fine-tuned across all 4 FaceForensics++ `c23` manipulation families (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`), exported to `models/face_forgery_efficientnet_b0.onnx` and executed via `cv2.dnn.readNetFromONNX()`.
- **Important:** All outputs are presented as **Potentially manipulated**, **No manipulation indicators detected**, or **Inconclusive**, framed strictly as forensic indicators to investigate.

---

## System Architecture

```text
Video Upload (app.py / VideoForensicsPipeline)
    │
    ▼
video_processing/   → Validation, metadata extraction, configurable frame sampling & timestamps
    │
    ├──► Spatial Analysis (detection/copy_move_detection.py)
    ├──► Temporal Analysis (detection/frame_manipulation.py)
    └──► AI / Face Analysis (detection/ai_face_manipulation.py + models/face_manipulation_config.json)
    │
    ▼
reporting/          → Cautious decision & Inconclusive logic, visual overlays, JSON & HTML reports
evaluation/         → Source-video leakage-free splitting, shortcut audits, per-category benchmarks
```

### Code Organization

```text
Video_Forgery_Detection/
├── app.py                              # Streamlit UI & end-to-end pipeline interface
├── requirements.txt                    # Classical CV dependencies only (OpenCV 4.x)
├── README.md
├── video_processing/                   # Validation, metadata, timestamped frame extraction, preprocessing
├── detection/                          # Copy-move, frame manipulation, and AI/face detectors
├── reporting/                          # Overlays, temporal plots, decision logic, JSON & HTML report generator
├── evaluation/                         # Metrics, source-video splits, shortcut/robustness audits, benchmark scripts
├── models/                             # EfficientNet-B0 ONNX, YuNet face detector ONNX, calibrated JSON & Haar fallback
│   ├── face_detection_yunet_2023mar.onnx
│   ├── face_forgery_efficientnet_b0.onnx
│   ├── face_manipulation_config.json
│   └── haarcascade_frontalface_default.xml
├── datasets/                           # Remote HTTP-Range streamer & manifest scripts (raw videos gitignored)
├── reports/                            # Saved benchmark JSON reports & generated per-video evidence outputs
└── tests/                              # Unit test suite (24 tests across all modules)
```

---

## Installation & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Streamlit Application
```bash
streamlit run app.py
```

### 3. Run the Unit Test Suite (`24 / 24` passing)
```bash
python -m unittest discover -s tests -v
```

### 4. Run Evaluation Scripts
```bash
# Controlled synthetic & perturbation spatial/temporal benchmark
python evaluation/run_spatial_temporal_benchmark.py

# Zero-disk cross-manipulation evaluation (30 unseen original vs 30 unseen Face2Face c23)
python evaluation/run_cross_manipulation_eval.py

# Zero-download HTTP-Range streamed benchmark (CSVTED & VideoSham)
python evaluation/run_streamed_benchmarks.py
```

---

## Evaluation Results (Reported Separately — Never Mixed)

All evaluations follow strict source-video / identity-disjoint splitting, metadata-shortcut auditing (`AUC = 0.5098` on FaceForensics++ `c23`), and frozen validation-only thresholds (`models/face_manipulation_config.json`).

### 1. Held-Out Multi-Compression, Multi-Method Benchmark — FaceForensics++ `c23` & `c40` (`EfficientNet-B0` ONNX + YuNet, identity-disjoint)
*Fine-tuned on `train` (`n = 450` videos across `c23 + c40` and all 4 manipulation types with frozen early blocks `features[:4]`, Mixup, and JPEG/resize/color domain augmentations), early-stopped and calibrated on unseen-identity `val` (`n = 108`, ROC-AUC **0.8603**), and evaluated once on untouched held-out `test c23` (`n = 72`) and `test c40` (`n = 72`, heavy compression).*

| Split & Evaluation View | n | ROC-AUC | Accuracy | Precision | Recall | FPR@high |
|---|---:|---:|---:|---:|---:|---:|
| **Test `c23` — Decided predictions** | 34 | **0.8915** *(all 72)* | **94.1%** | **92.0%** | **100.0%** | **8.3%** |
| **Test `c23` — All 72 (`center = 0.345`)** | 72 | **0.8915** | **81.9%** | **81.8%** | **93.8%** | — |
| **Test `c40` (heavy compression) — Decided** | 30 | **0.8550** *(all 72)* | **93.3%** | **100.0%** | **88.9%** | **0.0%** |
| **Test `c40` (heavy compression) — All 72** | 72 | **0.8550** | **77.8%** | **84.8%** | **81.2%** | — |

Per-method held-out `c23` ROC-AUC: `Deepfakes` **0.9618**, `Face2Face` **0.8993**, `FaceSwap` **0.8438**, `NeuralTextures` **0.8646** (`c40`: **0.9132 / 0.8785 / 0.8403 / 0.7743**).

### 2. Cross-Manipulation Generalization — FaceForensics++ `c23` Face2Face (`n = 60`, zero retuning)
*Evaluated on 30 unseen `original` + 30 unseen `Face2Face` `c23` videos (`file_pairs[25:40]`, 0 identity overlap with `dev`) using the exact frozen `models/face_manipulation_config.json` without changing any weights or thresholds.*

| Evaluation View | n | ROC-AUC | Precision | Recall | F1-score | FPR | Inconclusive % | Confusion (TN/FP/FN/TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Decided predictions (excluding Inconclusive band)** | 51 | **0.4244** | **0.2857** | **0.0741** | **0.1176** | **0.2083** | **15.0%** (`9/60`) | `19 / 5 / 25 / 2` |
| **All 60 videos (frozen center threshold, no abstention)** | 60 | **0.3944** | 0.3000 | 0.1000 | 0.1500 | 0.2333 | — | `23 / 7 / 27 / 3` |

*Why performance drops on Face2Face:* Unlike autoencoder `Deepfakes` (which blur/smooth the swapped face, lowering `lap_var_ratio` and high-frequency `log-FFT` energy), `Face2Face` is a graphics expression-reenactment method that preserves the subject's original high-frequency skin texture (`lap_var_ratio_mean = 1.2224`, `log_fft_high_ratio_mean = 0.5052`).

### 3. Controlled Synthetic & Perturbation Benchmark — `synthetic_controlled` (`n = 36`, reported separately)
*Clearly labelled synthetic verification set derived from real `original_035.mp4` + 3 moving textured scenes (12 authentic controls including unedited, brightness `+20`, and `0.75x` resize/recompression vs. 8 targeted manipulations per category). Never mixed with genuine benchmarks.*

| Detector | Target Category | Precision | Recall | F1-score | FPR | Inconclusive % | Confusion (TN/FP/FN/TP) | Avg Runtime (s) | Avg Peak Mem (MB) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `copy_move_sift_ransac` | `spatial_copy_move` | **1.000** | **0.875** | **0.933** | **0.000** | 0.0% | `12 / 0 / 1 / 7` | 0.258 | 3.96 |
| `frame_manipulation_diff_hist_dhash` | `temporal_frame_manipulation` | **1.000** | **0.875** | **0.933** | **0.000** | 0.0% | `12 / 0 / 1 / 7` | 0.100 | 4.46 |

---

## Known Limitations & Ethics

- **Indicators, not proof:** Composite scores are **uncalibrated classical forensic indicators**, not calibrated probabilities or definitive proof that a video is authentic or forged. Human forensic review is always required.
- **Generalization limits of classical deepfake cues:** Handcrafted blur and 2D log-FFT features detect autoencoder face-swap smoothing (`Deepfakes`, partially `NeuralTextures`), but fail on texture-preserving expression reenactment (`Face2Face`), invert on sharper 3D mesh warps (`FaceSwap`), and cannot reliably detect all modern generative AI / diffusion videos.
- **Compression, soft focus, and bokeh:** Heavy lossy recompression suppresses noise residuals, SIFT keypoints, and FFT cues (triggering low-signal `Inconclusive` verdicts), while soft-focus authentic clips or shallow depth-of-field bokeh can trigger false positives.
- **Static-scene & single-spike guards:** To prevent false alarms on tripod shots, natural head nods, and legitimate editorial cuts, static-scene guards suppress low-motion copy-move/duplication alerts and single isolated optical-flow spikes downgrade to `Inconclusive`.
- **Classical face localization:** OpenCV Haar cascades (`haarcascade_frontalface_default.xml`) degrade on profile poses, occlusions, and extreme lighting; videos with fewer than 3 valid face pairs return `Inconclusive`.

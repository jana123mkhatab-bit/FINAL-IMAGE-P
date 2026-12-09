# Video Forgery Detection — Traditional Computer Vision

A modular Video Forgery Detection system built **exclusively with traditional image processing and computer vision techniques** (OpenCV 4.14, NumPy, SciPy, scikit-image, pandas, Matplotlib, Streamlit). It analyzes spatial and temporal cues across video frames to surface **indicators of possible manipulation**—never as absolute proof of forgery.

## Scope & Technical Restrictions

- **Allowed:** Classical image processing and computer vision (`opencv-python>=4.8.0,<5.0.0`, `numpy`, `scipy`, `scikit-image`, `Pillow`, `pandas`, `matplotlib`, classical `scikit-learn` evaluation/splitting utilities, and `streamlit`).
- **Strictly excluded:** CNNs, RNNs, LSTMs, GRUs, Transformers, pretrained neural networks, and deep-learning feature extractors or classifiers (zero PyTorch, TensorFlow, Keras, or neural-network weights).
- **Important:** All outputs are presented as **Potentially manipulated**, **No manipulation indicators detected**, or **Inconclusive**, framed strictly as forensic indicators to investigate.

---

## System Architecture

```text
Video Upload (app.py / VideoForensicsPipeline)
    │
    ▼
video_processing/   → Validation, metadata extraction, configurable frame sampling & timestamps
    │
    ├──► Spatial Analysis (detection/splicing_detection.py, copy_move_detection.py)
    ├──► Temporal Analysis (detection/frame_manipulation.py, temporal_analysis.py)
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
├── analysis/                           # Noise residuals, 2D FFT, LBP/Laplacian texture, Farneback flow, face ROI
├── detection/                          # Splicing, copy-move, frame manipulation, optical flow, AI/face detectors
├── reporting/                          # Overlays, temporal plots, decision logic, JSON & HTML report generator
├── evaluation/                         # Metrics, source-video splits, shortcut/robustness audits, benchmark scripts
├── models/                             # Classical calibrated JSON config & OpenCV Haar XML (NO neural weights)
│   ├── face_manipulation_config.json
│   └── haarcascade_frontalface_default.xml
├── datasets/                           # Remote HTTP-Range streamer & manifest scripts (raw videos gitignored)
├── reports/                            # Saved benchmark JSON reports & generated per-video evidence outputs
└── tests/                              # Unit test suite (32 tests across all modules)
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

### 3. Run the Unit Test Suite (`32 / 32` passing)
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

### 1. Held-Out Within-Dataset Benchmark — FaceForensics++ `c23` Deepfakes (`n = 28`, identity-disjoint)
*Calibrated strictly on the 70% `dev` split (`n = 72`, 18 identity groups); evaluated once on the untouched 30% `test` split (`n = 28`, 7 unseen identity groups).*

| Evaluation View | n | ROC-AUC | Precision | Recall | F1-score | FPR | Inconclusive % | Confusion (TN/FP/FN/TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Decided predictions (excluding Inconclusive band)** | 21 | **0.8367** *(all 28)* | **0.7692** | **1.0000** | **0.8696** | **0.2727** | **25.0%** (`7/28`) | `8 / 3 / 0 / 10` |
| **All 28 test videos (frozen center threshold, no abstention)** | 28 | **0.8367** | 0.7059 | 0.8571 | 0.7742 | 0.3571 | — | `9 / 5 / 2 / 12` |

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
| `splicing_noise_texture_color` | `spatial_splicing` | **1.000** | **1.000** | **1.000** | **0.000** | 60.0% | `12 / 0 / 0 / 8` | 0.484 | 12.56 |
| `copy_move_sift_ransac` | `spatial_copy_move` | **1.000** | **0.750** | **0.857** | **0.000** | 0.0% | `12 / 0 / 2 / 6` | 0.241 | 3.93 |
| `frame_manipulation_diff_hist_dhash` | `temporal_frame_manipulation` | **1.000** | **0.875** | **0.933** | **0.000** | 0.0% | `12 / 0 / 1 / 7` | 0.090 | 0.80 |
| `temporal_optical_flow` | `temporal_frame_manipulation` | **1.000** | **0.125** | **0.222** | **0.000** | 0.0% | `12 / 0 / 7 / 1` | 0.477 | 11.60 |

---

## Known Limitations & Ethics

- **Indicators, not proof:** Composite scores are **uncalibrated classical forensic indicators**, not calibrated probabilities or definitive proof that a video is authentic or forged. Human forensic review is always required.
- **Generalization limits of classical deepfake cues:** Handcrafted blur and 2D log-FFT features detect autoencoder face-swap smoothing (`Deepfakes`, partially `NeuralTextures`), but fail on texture-preserving expression reenactment (`Face2Face`), invert on sharper 3D mesh warps (`FaceSwap`), and cannot reliably detect all modern generative AI / diffusion videos.
- **Compression, soft focus, and bokeh:** Heavy lossy recompression suppresses noise residuals, SIFT keypoints, and FFT cues (triggering low-signal `Inconclusive` verdicts), while soft-focus authentic clips or shallow depth-of-field bokeh can trigger false positives.
- **Static-scene & single-spike guards:** To prevent false alarms on tripod shots, natural head nods, and legitimate editorial cuts, static-scene guards suppress low-motion copy-move/duplication alerts and single isolated optical-flow spikes downgrade to `Inconclusive`.
- **Classical face localization:** OpenCV Haar cascades (`haarcascade_frontalface_default.xml`) degrade on profile poses, occlusions, and extreme lighting; videos with fewer than 3 valid face pairs return `Inconclusive`.

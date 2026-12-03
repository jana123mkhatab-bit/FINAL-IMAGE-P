# Image Forgery Detection - Streamlit app

Detects **splicing** and **copy-move** edits and marks **which pixels** were changed, using the two
models trained in `Image_Forgery_Detection.ipynb` (Colab).

| Check | Model | tampCOCO test F1 | CASIA v1 F1 (never seen) |
|---|---|---|---|
| Splicing | SegFormer MiT-B2, input RGB + ELA + median residual + Laplacian | 0.949 | 0.304 |
| Copy-move | same + self-similarity layer | 0.923 | - |

## Files
| File | What it is |
|---|---|
| `app.py` | the Streamlit interface |
| `forgery_models.py` | models, course feature maps, post-processing (same code as the notebook) |
| `models/` | put `splicing_best.pt` and `copymove_best.pt` here (Drive: `forgery_project/checkpoints/`) |
| `samples/` | optional demo images, listed in the app |
| `run_app.bat` | double-click to start the app on Windows |
| `Image_Forgery_Detection.ipynb` | the training / evaluation notebook |

## Setup (once)
1. Install Python 3.10-3.12.
2. Open a terminal in this folder and run:
   ```
   pip install -r requirements.txt
   ```
   To use the RTX GPU instead of the CPU, install the CUDA build of PyTorch first, using the command
   that https://pytorch.org/get-started/locally/ shows for Windows + pip + CUDA. The app works on the CPU too
   (a few seconds per image).
3. Download `splicing_best.pt` and `copymove_best.pt` from Drive into `models/`.

## Run
Double-click `run_app.bat`, or run `streamlit run app.py`. The app opens at http://localhost:8501.
The first start needs internet once (it downloads the small SegFormer configuration; no ImageNet weights).

## What the app shows
- **Result**: per model, a verdict, the probability heat-map, and the detected regions after post-processing.
- **Course feature maps**: ELA, median-filter residual and Laplacian residual of the uploaded image.
- **Post-processing (sidebar)**: thresholding -> region growing from confident seeds -> removal of small
  connected components; each region's area and compactness (area / perimeter^2) are listed.

## Limits
Best on JPEG photos saved once. Screenshots, heavy resizing or social-media re-compression remove many of the
traces the models use. Large photos are reduced to at most 1024 px (adjustable in the sidebar).

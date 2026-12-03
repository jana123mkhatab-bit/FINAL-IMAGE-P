"""
Image Forgery Detection - Streamlit app
Run:  streamlit run app.py
Needs models/splicing_best.pt and models/copymove_best.pt (from Google Drive: forgery_project/checkpoints/).
"""
import glob
import hashlib
import io
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import forgery_models as fm

APP_DIR = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Image Forgery Detection", layout="wide")


@st.cache_resource(show_spinner="Loading the trained models...")
def get_models(model_dir):
    return fm.load_models(model_dir)


def to_png(arr):
    ok, buf = cv2.imencode(".png", arr)
    return buf.tobytes()


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Settings")
model_dir = st.sidebar.text_input("Model folder", os.path.join(APP_DIR, "models"))
st.sidebar.markdown("**Post-processing** (region-based segmentation + description lectures)")
seed_t = st.sidebar.slider("Seed threshold (region growing starts here)", 0.5, 0.99, 0.80, 0.01)
grow_t = st.sidebar.slider("Grow threshold (region grows down to here)", 0.10, 0.90, 0.40, 0.05)
min_area = st.sidebar.slider("Minimum region area (% of image)", 0.0, 5.0, 0.1, 0.05,
                             help="Smaller regions are ignored as noise. Copy-moved objects are often small "
                                  "(an 80x60 px object is about 0.1% of a 1240x1772 image), so keep this low.")
LARGE_AREA = st.sidebar.slider("Mark as uncertain above (% of image marked)", 30, 90, 50, 5) / 100
full_res = st.sidebar.radio(
    "Analysis mode", ["Full resolution (recommended)", "Fast (shrink the image)"], index=0,
    help="Full resolution scans the photo in 640-px tiles, the size of the training images. Shrinking a large "
         "photo removes the fine JPEG and noise traces the models look for, so edits can be missed.",
).startswith("Full")
max_side = 4096 if full_res else st.sidebar.select_slider("Max image side (px)", [512, 768, 1024, 1536], value=1024)
st.sidebar.caption(f"Running on: **{fm.DEVICE.upper()}**")

models = get_models(model_dir)

# ---------------------------------------------------------------- header + input
st.title("Image Forgery Detection & Localization")
st.write("Upload a photo. Each trained model looks for one type of edit and marks **which pixels** were changed.")

missing = [t for t in ("splicing", "copy-move") if t not in models]
if missing:
    st.warning(f"Model file(s) not found for: {', '.join(missing)}. Put `splicing_best.pt` and `copymove_best.pt` "
               f"(Drive: forgery_project/checkpoints/) into `{model_dir}`.")

samples = sorted(p for p in glob.glob(os.path.join(APP_DIR, "samples", "*"))
                 if p.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")))
col_up, col_sample = st.columns([2, 1])
upload = col_up.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp"])
sample = col_sample.selectbox("...or try a sample", ["-"] + [os.path.basename(p) for p in samples])

data, name = None, None
if upload is not None:
    data, name = upload.getvalue(), upload.name
elif sample != "-":
    name = sample
    with open(os.path.join(APP_DIR, "samples", sample), "rb") as fh:
        data = fh.read()

if data is None:
    st.info("Upload an image to start.")
    st.stop()

img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)   # decoded as-is: no re-compression
if img is None:
    st.error("Could not read this file as an image.")
    st.stop()
img, scale = fm.prepare(img, max_side)
is_jpeg = data[:3] == b"\xff\xd8\xff"
if scale < 1:
    st.caption(f"Image reduced to {img.shape[1]}×{img.shape[0]} px for analysis (scale {scale:.2f}).")
if not is_jpeg:
    st.caption("Note: this file is not a JPEG. The models also use JPEG compression traces (ELA), "
               "so results on PNG files or screenshots can be weaker.")

# ---------------------------------------------------------------- analysis
@st.cache_data(show_spinner=False, max_entries=8)
def run_models(_models, key, img_bgr, tiled):
    """Probability maps for each model; cached so moving the post-processing sliders doesn't re-run the models."""
    out = {}
    for task, model in _models.items():
        bar = st.progress(0.0, text=f"{task}: scanning the image...")
        if tiled:
            out[task] = fm.predict_tiled(model, img_bgr, progress=lambda f: bar.progress(f, text=f"{task}: {f:.0%}"))
        else:
            out[task] = fm.predict(model, img_bgr)
        bar.empty()
    return out

probs = run_models(models, (hashlib.md5(data).hexdigest(), img.shape, full_res, tuple(models)), img, full_res)
results = {}
for task, prob in probs.items():
    mask, regions = fm.postprocess(prob, seed_t, grow_t, min_area / 100)
    # confident regions (they contain a seed pixel) that the minimum-area filter removed
    _, all_regions = fm.postprocess(prob, seed_t, grow_t, 0)
    too_small = [g for g in all_regions if g["area_pct"] < min_area]
    results[task] = dict(prob=prob, mask=mask, regions=regions, too_small=too_small)

tab_res, tab_maps, tab_about = st.tabs(["Result", "Course feature maps", "How it works"])

with tab_res:
    st.subheader(f"Result for `{name}`")
    cols = st.columns(len(results) or 1)
    for col, (task, r) in zip(cols, results.items()):
        marked = float(r["mask"].mean())
        r["verdict"] = ("UNCERTAIN" if marked > LARGE_AREA else "EDIT FOUND") if r["regions"] else "no edit found"
        col.metric(f"{task.capitalize()}", r["verdict"], f"max probability {r['prob'].max():.2f}",
                   delta_color="inverse" if r["verdict"] == "EDIT FOUND" else "off")
    for task, r in results.items():
        if r["too_small"]:
            biggest = max(g["area_pct"] for g in r["too_small"])
            st.info(f"**{task.capitalize()}: {len(r['too_small'])} confident spot(s) were ignored because they are "
                    f"smaller than the minimum region area** (largest: {biggest:.3f}% of the image, limit: "
                    f"{min_area:.2f}%). Lower *Minimum region area* in the sidebar to "
                    f"{np.floor(biggest / 0.05) * 0.05:.2f}% or less to show them.")
        if r["verdict"] == "UNCERTAIN":
            st.warning(f"**{task.capitalize()}: {100 * r['mask'].mean():.0f}% of the image is marked.** A real edit is "
                       "usually a smaller part of a photo. Marking most of the image means the picture as a whole looks "
                       "unlike the camera photos the model was trained on - for example a graphic design or collage, "
                       "a screenshot with borders, or a heavily processed image. Treat this result as unreliable; "
                       "cropping away borders and using the original photo file helps.")
    for task, r in results.items():
        st.markdown(f"#### {task.capitalize()} model")
        c1, c2, c3 = st.columns(3)
        c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="uploaded image", width="stretch")
        c2.image(fm.heatmap_image(r["prob"]), width="stretch",
                 caption=f"probability heat-map (black = 0, yellow = 1) - max {r['prob'].max():.2f}")
        c3.image(fm.overlay(img, r["mask"], r["prob"]), caption="detected regions (after post-processing)",
                 width="stretch")
        if r["regions"]:
            table = pd.DataFrame(r["regions"]).drop(columns="bbox")
            table.columns = ["area (% of image)", "mean probability", "compactness"]
            st.dataframe(table.round(3), width="stretch")
            st.download_button(f"Download {task} mask (PNG)", to_png(r["mask"] * 255),
                               file_name=f"{os.path.splitext(name)[0]}_{task}_mask.png", key=f"dl_{task}")
        else:
            st.caption("No region passed the post-processing (seed and area thresholds in the sidebar).")
    with st.expander("AI-generated image / AI-edited region checks"):
        st.write("Coming next: **B-Free** (whole image made by AI) and **TruFor** (region regenerated by AI). "
                 "They are evaluated in the notebook (sections 6-7) and will be added here as extra checks.")

with tab_maps:
    st.write("These maps hide the picture's **content** and show traces of **editing**. "
             "They are extra input channels of both models. Contrast stretching and gamma correction are applied for display only.")
    maps = [("Original", cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "-"),
            ("Error Level Analysis", fm.gamma_correct(fm.contrast_stretch(fm.ela_map(img))),
             "Compression: |f̂ − f| after re-saving at JPEG quality 90"),
            ("Median-filter residual", fm.gamma_correct(fm.contrast_stretch(fm.median_residual(img))),
             "Restoration: f − median₃ₓ₃(f), the noise left after removing the scene"),
            ("Laplacian residual", fm.gamma_correct(fm.contrast_stretch(fm.laplacian_residual(img))),
             "Boundary segmentation: point-detection mask [1 1 1; 1 −8 1; 1 1 1]")]
    cols = st.columns(4)
    for col, (title, im, lecture) in zip(cols, maps):
        col.image(im, caption=title, width="stretch", clamp=True)
        col.caption(lecture)

with tab_about:
    st.markdown("""
**Models** (trained in the Colab notebook)
| Check | Model | Test F1 (tampCOCO) | F1 on CASIA v1 (never seen) |
|---|---|---|---|
| Splicing | SegFormer MiT-B2, input RGB + ELA + median residual + Laplacian | 0.949 | 0.304 |
| Copy-move | same + self-similarity layer | 0.923 | — |

**Post-processing (course lectures)**
1. *Thresholding* of the probability map at the grow threshold.
2. *Region growing*: a region is kept only if it contains a confident seed pixel (≥ seed threshold).
3. *Connected components + area descriptor*: regions smaller than the minimum area are removed.
4. The table reports each region's *area* and *compactness* = area / perimeter².

**Limits**: results are strongest on JPEG photos saved once. Screenshots, heavy resizing or social-media
re-compression remove many of the traces the models rely on.
""")

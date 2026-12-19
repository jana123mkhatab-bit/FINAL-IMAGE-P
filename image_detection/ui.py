"""Image Forgery Detection UI module (called by the unified app.py)."""

from __future__ import annotations

import glob
import hashlib
import io
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from video_detection.models import detect_copy_move_in_frame

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _to_png(arr: np.ndarray) -> bytes:
    _, buf = cv2.imencode(".png", arr)
    return buf.tobytes()


def _classical_ela(bgr: np.ndarray, quality: int = 90) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return np.zeros(bgr.shape[:2], dtype=np.uint8)
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    diff = np.abs(bgr.astype(np.float32) - dec.astype(np.float32)).mean(axis=2)
    m = float(diff.max())
    return np.clip((diff / max(m, 1e-5)) * 255.0, 0, 255).astype(np.uint8)


def _classical_median_residual(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    res = np.abs(gray - cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32))
    m = float(res.max())
    return np.clip((res / max(m, 1e-5)) * 255.0, 0, 255).astype(np.uint8)


def _classical_laplacian(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    m = float(lap.max())
    return np.clip((lap / max(m, 1e-5)) * 255.0, 0, 255).astype(np.uint8)


def _render_classical_fallback_image_mode(img: np.ndarray, name: str, err_msg: str) -> None:
    """Graceful classical image forensics view when PyTorch is not installed."""
    st.warning(
        f"**Deep-learning image models unavailable** (`{err_msg}`). "
        "Running **Classical Forensic Mode** (SIFT+RANSAC Copy-Move, Error Level Analysis, "
        "Median Noise Residual, and Laplacian Edge Map) instead."
    )
    cm = detect_copy_move_in_frame(img, feature_type="sift", min_inliers=8)
    verdict = "Potentially manipulated (Copy-Move)" if cm["flagged"] else "No copy-move indicators detected"
    css_cls = "verdict-suspicious" if cm["flagged"] else "verdict-clean"
    st.markdown(
        f"""
        <div class="verdict-card {css_cls}">
            <div class="verdict-title">{verdict}</div>
            <p class="verdict-desc">File: <code>{name}</code> | Keypoints: {cm['n_keypoints']} | RANSAC inliers: {cm['n_inliers']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Uploaded Image", use_container_width=True)
    c2.image(_classical_ela(img), caption="Error Level Analysis (JPEG Q90)", use_container_width=True)
    c3.image(_classical_median_residual(img), caption="Median-Filter Noise Residual", use_container_width=True)
    c4.image(_classical_laplacian(img), caption="Laplacian High-Pass Residual", use_container_width=True)


def render_image_forgery_app() -> None:
    """Render the Image Forgery Detection & Localization Streamlit interface."""
    st.markdown(
        """
        <div class="forensic-hero">
            <h1>🖼️ Image Forgery Detection &amp; Localization</h1>
            <p>
                Detects pixel-level <strong>Splicing</strong> &amp; <strong>Copy-Move</strong> edits (SegFormer MiT-B2)
                and checks whether the whole photo is <strong>AI-generated</strong> (Community Forensics ViT-S/16 + Fourier fusion).
            </p>
            <div class="status-row">
                <span class="status-chip">SegFormer Splicing</span>
                <span class="status-chip">SegFormer Copy-Move</span>
                <span class="status-chip">ViT-S/16 AI Detector</span>
                <span class="status-chip">ELA &amp; Noise Maps</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dl_available = True
    dl_error = ""
    ai = None
    fm = None
    try:
        from image_detection import ai_detector as ai  # type: ignore
        from image_detection import models as fm  # type: ignore
    except Exception as exc:
        dl_available = False
        dl_error = f"{type(exc).__name__}: {exc}"

    samples = sorted(
        p
        for p in glob.glob(os.path.join(APP_DIR, "samples", "*"))
        if p.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"))
    )

    col_up, col_sample = st.columns([2.2, 1])
    upload = col_up.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp"])
    sample = col_sample.selectbox("Or try a sample image", ["-"] + [os.path.basename(p) for p in samples])

    data, name = None, None
    if upload is not None:
        data, name = upload.getvalue(), upload.name
    elif sample != "-":
        name = sample
        with open(os.path.join(APP_DIR, "samples", sample), "rb") as fh:
            data = fh.read()

    if not dl_available:
        if data is None:
            st.info(
                f"PyTorch is currently installing or not available (`{dl_error}`). "
                "Upload an image to run **Classical Forensic Mode** (ELA, Noise Residual, Copy-Move), "
                "or switch to **Video Forgery Detection** in the sidebar."
            )
            return
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Could not decode the uploaded file as an image.")
            return
        _render_classical_fallback_image_mode(img, name or "image", dl_error)
        return

    @st.cache_resource(show_spinner="Loading SegFormer splicing & copy-move models...")
    def get_models(model_dir: str):
        return fm.load_models(model_dir)

    @st.cache_resource(show_spinner="Loading AI-image detector (Community Forensics ViT-S/16)...")
    def get_ai(model_dir: str):
        try:
            return ai.load_detector(model_dir), ai.load_course_parts(model_dir), None
        except Exception as e:
            return None, None, f"{type(e).__name__}: {e}"

    @st.cache_data(show_spinner="Checking whether the image is AI-generated...", max_entries=8)
    def run_ai(_net, _parts, key, file_bytes):
        return ai.analyse(_net, _parts, file_bytes)

    # Sidebar settings
    st.sidebar.header("Image Settings")
    model_dir = st.sidebar.text_input("Model folder", os.path.join(APP_DIR, "models"))
    seed_t = st.sidebar.slider("Seed threshold (region growing)", 0.50, 0.99, 0.80, 0.01)
    grow_t = st.sidebar.slider("Grow threshold", 0.10, 0.90, 0.40, 0.05)
    min_area = st.sidebar.slider("Minimum region area (% of image)", 0.0, 5.0, 0.5, 0.05)
    large_area = st.sidebar.slider("Mark uncertain above (% marked)", 30, 90, 50, 5) / 100
    full_res = st.sidebar.radio(
        "Analysis mode",
        ["Full resolution (recommended)", "Fast (shrink image)"],
        index=0,
    ).startswith("Full")
    max_side = 4096 if full_res else st.sidebar.select_slider("Max image side (px)", [512, 768, 1024, 1536], value=1024)
    check_ai = st.sidebar.checkbox("Check if whole image is AI-generated", value=True)
    st.sidebar.caption(f"Compute device: **{fm.DEVICE.upper()}**")

    models = get_models(model_dir)
    ai_net, ai_parts, ai_error = get_ai(model_dir) if check_ai else (None, None, None)

    missing = [t for t in ("splicing", "copy-move") if t not in models]
    if missing:
        st.warning(
            f"Model file(s) not found for: {', '.join(missing)}. Place `splicing_best.pt` and `copymove_best.pt` "
            f"into `{model_dir}` (if using Git LFS, run `git lfs pull`)."
        )

    if data is None:
        st.info("Upload an image above (or select a sample) to start forensic analysis.")
        return

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Could not read this file as an image.")
        return

    img, scale = fm.prepare(img, max_side)
    is_jpeg = data[:3] == b"\xff\xd8\xff"
    if scale < 1:
        st.caption(f"Image scaled to {img.shape[1]}x{img.shape[0]} px (scale {scale:.2f}).")
    if not is_jpeg:
        st.caption("Note: non-JPEG input — ELA compression cues may be weaker on PNGs or screenshots.")

    @st.cache_data(show_spinner=False, max_entries=8)
    def run_models(_models, key, img_bgr, tiled):
        out = {}
        for task, model in _models.items():
            bar = st.progress(0.0, text=f"{task}: scanning image...")
            if tiled:
                out[task] = fm.predict_tiled(model, img_bgr, progress=lambda f: bar.progress(f, text=f"{task}: {f:.0%}"))
            else:
                out[task] = fm.predict(model, img_bgr)
            bar.empty()
        return out

    probs = run_models(models, (hashlib.md5(data).hexdigest(), img.shape, full_res, tuple(models)), img, full_res)
    ai_res = run_ai(ai_net, ai_parts, hashlib.md5(data).hexdigest(), data) if ai_net is not None else None

    results = {}
    for task, prob in probs.items():
        mask, regions = fm.postprocess(prob, seed_t, grow_t, min_area / 100)
        results[task] = dict(prob=prob, mask=mask, regions=regions)

    tab_res, tab_maps, tab_about = st.tabs(["📊 Forensic Result", "🔬 Feature Maps", "ℹ️ Model Info"])

    with tab_res:
        if ai_res is not None:
            is_ai = bool(ai_res["is_ai"])
            css_cls = "verdict-suspicious" if is_ai else "verdict-clean"
            label = "AI-GENERATED IMAGE DETECTED" if is_ai else "Looks Like a Real Camera Photo"
            st.markdown(
                f"""
                <div class="verdict-card {css_cls}">
                    <div class="verdict-title">{label} — AI Probability: {ai_res['prob_ai']:.1%}</div>
                    <p class="verdict-desc">
                        File: <code>{name}</code> | Group: <em>{ai_res['group']}</em> |
                        Score: {ai_res['score']:+.2f} vs threshold {ai_res['threshold']:+.2f}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if ai_res["crop_boxes"] is not None:
                with st.expander("View 5 full-resolution detector crops"):
                    st.image(
                        ai.crops_image(
                            Image.open(io.BytesIO(data)).convert("RGB"),
                            ai_res["crop_boxes"],
                            ai_res["crop_logits"],
                        ),
                        use_container_width=True,
                    )
        elif check_ai and ai_error:
            st.warning(f"AI-image check unavailable ({ai_error}).")

        if results:
            st.subheader("Localized Pixel Edits")
            cols = st.columns(len(results))
            for col, (task, r) in zip(cols, results.items()):
                marked = float(r["mask"].mean())
                r["verdict"] = ("UNCERTAIN" if marked > large_area else "EDIT FOUND") if r["regions"] else "Clean"
                r["spot"] = fm.strongest_spot(r["prob"], grow_t)
                if r["regions"]:
                    why = f"largest region {r['regions'][0]['area_pct']:.2f}% of image (minimum {min_area:.2f}%)"
                elif r["spot"]["peak"] >= seed_t:
                    why = (f"strongest spot {r['spot']['peak']:.2f} but only {r['spot']['area_pct']:.3f}% of image "
                           f"(minimum {min_area:.2f}%)")
                else:
                    why = f"highest probability {r['spot']['peak']:.2f} (seed threshold {seed_t:.2f})"
                col.metric(
                    f"{task.capitalize()}",
                    r["verdict"],
                    why,
                    delta_color="inverse" if r["verdict"] == "EDIT FOUND" else "off",
                )
            for task, r in results.items():
                st.markdown(f"#### {task.capitalize()} Localization")
                c1, c2, c3 = st.columns(3)
                c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Uploaded Image", use_container_width=True)
                c2.image(
                    fm.heatmap_image(r["prob"]),
                    use_container_width=True,
                    caption=f"Probability Heatmap (max {r['prob'].max():.2f})",
                )
                c3.image(
                    fm.overlay(img, r["mask"], r["prob"]),
                    caption="Detected Regions",
                    use_container_width=True,
                )
                if r["regions"]:
                    table = pd.DataFrame(r["regions"]).drop(columns="bbox")
                    table.columns = ["area (% of image)", "mean probability", "compactness"]
                    st.dataframe(table.round(3), use_container_width=True)
                    st.download_button(
                        f"Download {task} mask (PNG)",
                        _to_png(r["mask"] * 255),
                        file_name=f"{os.path.splitext(name or 'image')[0]}_{task}_mask.png",
                        key=f"dl_{task}",
                    )
                else:
                    sp = r["spot"]
                    if sp["peak"] >= seed_t:
                        x, y, w, h = sp["bbox"]
                        pad = max(w, h, 60)
                        x0, y0 = max(x - pad, 0), max(y - pad, 0)
                        x1, y1 = min(x + w + pad, img.shape[1]), min(y + h + pad, img.shape[0])
                        st.caption(
                            f"A small spot reached {sp['peak']:.2f} but covers only {sp['area_pct']:.3f}% of the image, "
                            f"below the minimum region area ({min_area:.2f}%), so it was treated as noise. If a small "
                            "object was edited, lower **Minimum region area** in the sidebar and check whether the spot "
                            "falls on it."
                        )
                        st.image(
                            fm.overlay(
                                img[y0:y1, x0:x1],
                                (r["prob"][y0:y1, x0:x1] >= grow_t).astype(np.uint8),
                                r["prob"][y0:y1, x0:x1],
                            ),
                            caption=f"zoom on the ignored spot ({task})",
                            width=320,
                        )
                    else:
                        st.caption("No region passed the post-processing (seed and area thresholds in the sidebar).")

    with tab_maps:
        maps = [
            ("Original", cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "Uploaded photo"),
            ("Error Level Analysis", fm.gamma_correct(fm.contrast_stretch(fm.ela_map(img))), "JPEG Q90 re-compression diff"),
            ("Median Residual", fm.gamma_correct(fm.contrast_stretch(fm.median_residual(img))), "High-frequency noise residual"),
            ("Laplacian Residual", fm.gamma_correct(fm.contrast_stretch(fm.laplacian_residual(img))), "Edge / boundary response"),
        ]
        if ai_res is not None and ai_res["spectrum"] is not None:
            maps.append(("Fourier Spectrum", ai.spectrum_image(ai_res["spectrum"]), "2D FFT log-magnitude of residual"))
        cols = st.columns(len(maps))
        for col, (title, im, desc) in zip(cols, maps):
            col.image(im, caption=title, use_container_width=True, clamp=True)
            col.caption(desc)

    with tab_about:
        st.markdown(
            """
            - **Splicing & Copy-Move:** SegFormer MiT-B2 trained on RGB + ELA + Median Residual + Laplacian (`tampCOCO` F1: **0.949** splicing, **0.923** copy-move).
            - **AI-Generated Image:** Community Forensics ViT-S/16 with 5 full-resolution crops + JPEG quality grouping + Fourier residual fusion (`bAcc = 0.928`, precision `0.995`).
            """
        )

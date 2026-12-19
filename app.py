"""Unified Image & Video Forgery Detection Streamlit Application.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import streamlit as st

from image_detection import render_image_forgery_app
from video_detection import render_video_forgery_app, run_analysis_pipeline

__all__ = ["run_analysis_pipeline", "main"]

APP_CSS = """
<style>
/* Luminous multi-pastel light canvas */
.stApp {
    background:
        radial-gradient(circle at 8% 10%, rgba(167, 139, 250, 0.14) 0%, transparent 36%),
        radial-gradient(circle at 92% 14%, rgba(244, 114, 182, 0.13) 0%, transparent 34%),
        radial-gradient(circle at 80% 88%, rgba(45, 212, 191, 0.13) 0%, transparent 38%),
        #faf9ff;
    color: #1e1b4b;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1260px;
}

/* Sidebar with soft pastel gradient */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f5f3ff 0%, #fdf2f8 52%, #ecfeff 100%);
    border-right: 1px solid #ddd6fe;
}

/* Hero banner (bright aurora pastel gradient) */
.forensic-hero {
    background: linear-gradient(135deg, #e0e7ff 0%, #fce7f3 48%, #ccfbf1 100%);
    border: 1.5px solid #c4b5fd;
    border-radius: 18px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.35rem;
    box-shadow: 0 10px 28px rgba(124, 58, 237, 0.11);
}
.forensic-hero h1 {
    margin: 0 0 0.4rem 0;
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #4338ca 0%, #7c3aed 50%, #db2777 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.forensic-hero p {
    margin: 0;
    color: #3730a3;
    font-size: 0.96rem;
    line-height: 1.55;
}

/* Verdict banner cards (vivid pastel gradients) */
.verdict-card {
    border-radius: 14px;
    padding: 1.15rem 1.45rem;
    margin: 0.85rem 0 1.15rem 0;
    border: 1px solid transparent;
    border-left: 6px solid;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
}
.verdict-clean {
    background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
    border-color: #6ee7b7;
    border-left-color: #059669;
    color: #065f46;
}
.verdict-suspicious {
    background: linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%);
    border-color: #fda4af;
    border-left-color: #e11d48;
    color: #9f1239;
}
.verdict-inconclusive {
    background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
    border-color: #fcd34d;
    border-left-color: #d97706;
    color: #92400e;
}
.verdict-title {
    font-size: 1.12rem;
    font-weight: 700;
    margin-bottom: 0.25rem;
}
.verdict-desc {
    font-size: 0.92rem;
    opacity: 0.94;
    margin: 0;
}
.verdict-desc code {
    background: rgba(255, 255, 255, 0.7);
    padding: 0.12rem 0.4rem;
    border-radius: 6px;
    color: inherit;
}

/* Sidebar brand badge (vibrant indigo-violet-pink gradient) */
.sidebar-brand {
    padding: 0.95rem 1.05rem;
    border-radius: 14px;
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 52%, #ec4899 100%);
    border: 1px solid rgba(255, 255, 255, 0.35);
    box-shadow: 0 6px 18px rgba(124, 58, 237, 0.24);
    margin-bottom: 0.95rem;
}
.sidebar-brand-title {
    font-weight: 800;
    font-size: 1.08rem;
    color: #ffffff;
    margin: 0;
}
.sidebar-brand-sub {
    font-size: 0.8rem;
    color: rgba(255, 255, 255, 0.9);
    margin: 0.18rem 0 0 0;
}

/* Metric cards with colorful top accent bars */
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e9d5ff;
    border-top: 4px solid #7c3aed;
    border-radius: 14px;
    padding: 0.9rem 1.05rem;
    box-shadow: 0 4px 12px rgba(124, 58, 237, 0.06);
}
div[data-testid="column"]:nth-of-type(4n+1) div[data-testid="stMetric"] {
    border-top-color: #6366f1;
}
div[data-testid="column"]:nth-of-type(4n+2) div[data-testid="stMetric"] {
    border-top-color: #ec4899;
}
div[data-testid="column"]:nth-of-type(4n+3) div[data-testid="stMetric"] {
    border-top-color: #14b8a6;
}
div[data-testid="column"]:nth-of-type(4n+4) div[data-testid="stMetric"] {
    border-top-color: #f59e0b;
}
div[data-testid="stMetric"] label {
    color: #4c1d95 !important;
    font-weight: 600 !important;
}

/* Multi-colored status chips */
.status-row {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-top: 0.8rem;
}
.status-chip {
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.26rem 0.75rem;
    border-radius: 999px;
    border: 1px solid;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
}
.status-chip:nth-child(4n+1) {
    background: #eef2ff;
    border-color: #a5b4fc;
    color: #4338ca;
}
.status-chip:nth-child(4n+2) {
    background: #fdf2f8;
    border-color: #f9a8d4;
    color: #be185d;
}
.status-chip:nth-child(4n+3) {
    background: #ecfdf5;
    border-color: #6ee7b7;
    color: #047857;
}
.status-chip:nth-child(4n+4) {
    background: #fffbeb;
    border-color: #fcd34d;
    color: #b45309;
}

/* File uploader card */
section[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(135deg, #ffffff 0%, #f5f3ff 100%);
    border: 2px dashed #a78bfa;
    border-radius: 14px;
}
section[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #ec4899;
    background: linear-gradient(135deg, #fdf2f8 0%, #eef2ff 100%);
}

/* Tabs polish */
button[data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    font-weight: 600;
    color: #6b7280;
    padding: 0.45rem 0.9rem;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #7c3aed !important;
    background: rgba(124, 58, 237, 0.08);
}

/* Expanders polish */
details[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #e9d5ff;
    border-radius: 14px;
    box-shadow: 0 2px 8px rgba(124, 58, 237, 0.05);
}

/* Vibrant gradient primary button */
button[kind="primary"] {
    background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 52%, #ec4899 100%) !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    color: #ffffff !important;
    box-shadow: 0 6px 16px rgba(124, 58, 237, 0.28) !important;
}
button[kind="primary"]:hover {
    filter: brightness(1.05);
}
</style>
"""


def _check_env_badges() -> tuple[bool, bool]:
    has_torch = importlib.util.find_spec("torch") is not None
    models_dir = Path(__file__).resolve().parent / "models"
    has_video_onnx = (models_dir / "face_forgery_efficientnet_b0.onnx").exists()
    return has_torch, has_video_onnx


def main() -> None:
    st.set_page_config(
        page_title="ForensicGuard — Image & Video Forgery Detection",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)

    has_torch, has_video_onnx = _check_env_badges()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <p class="sidebar-brand-title">🔍 ForensicGuard</p>
                <p class="sidebar-brand-sub">Unified Image &amp; Video Forgery Suite</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Default to Image if PyTorch is available, otherwise Video so the user lands on a ready mode
        default_idx = 0 if has_torch else 1
        mode = st.radio(
            "Detection Mode",
            ["Image Forgery Detection", "Video Forgery Detection"],
            index=default_idx,
        )

        st.caption(
            f"Image AI (PyTorch): {'✅ Ready' if has_torch else '⚠️ Classical fallback'}  \n"
            f"Video AI (ONNX/YuNet): {'✅ Ready' if has_video_onnx else '⚠️ Classical fallback'}"
        )
        st.divider()

    if mode == "Image Forgery Detection":
        render_image_forgery_app()
    else:
        render_video_forgery_app()


if __name__ == "__main__":
    main()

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
/* Neutral light canvas */
.stApp {
    background:
        radial-gradient(circle at 8% 10%, rgba(168, 162, 158, 0.10) 0%, transparent 36%),
        radial-gradient(circle at 92% 14%, rgba(168, 162, 158, 0.08) 0%, transparent 34%),
        radial-gradient(circle at 80% 88%, rgba(168, 162, 158, 0.08) 0%, transparent 38%),
        #fafaf9;
    color: #292524;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1260px;
}

/* Sidebar with soft neutral gradient */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f5f5f4 0%, #f5f5f4 52%, #efedeb 100%);
    border-right: 1px solid #e0dedb;
}

/* Hero banner (neutral gradient) */
.forensic-hero {
    background: linear-gradient(135deg, #f5f5f4 0%, #efedeb 48%, #e7e5e4 100%);
    border: 1.5px solid #d6d3d1;
    border-radius: 18px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.35rem;
    box-shadow: 0 10px 28px rgba(41, 37, 36, 0.07);
}
.forensic-hero h1 {
    margin: 0 0 0.4rem 0;
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #292524 0%, #44403c 50%, #57534e 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.forensic-hero p {
    margin: 0;
    color: #57534e;
    font-size: 0.96rem;
    line-height: 1.55;
}

/* Verdict banner cards (muted tints) */
.verdict-card {
    border-radius: 14px;
    padding: 1.15rem 1.45rem;
    margin: 0.85rem 0 1.15rem 0;
    border: 1px solid transparent;
    border-left: 6px solid;
    box-shadow: 0 4px 14px rgba(41, 37, 36, 0.06);
}
.verdict-clean {
    background: linear-gradient(135deg, #f6f7f4 0%, #eceee8 100%);
    border-color: #cdd3c6;
    border-left-color: #5f7a5c;
    color: #3f5240;
}
.verdict-suspicious {
    background: linear-gradient(135deg, #f8f5f4 0%, #f0e9e7 100%);
    border-color: #d9c8c4;
    border-left-color: #a0524a;
    color: #74382f;
}
.verdict-inconclusive {
    background: linear-gradient(135deg, #f8f6f1 0%, #f0ebe0 100%);
    border-color: #d9cfb8;
    border-left-color: #a3854a;
    color: #6b5528;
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

/* Sidebar brand badge (dark neutral gradient) */
.sidebar-brand {
    padding: 0.95rem 1.05rem;
    border-radius: 14px;
    background: linear-gradient(135deg, #44403c 0%, #4e4945 52%, #57534e 100%);
    border: 1px solid rgba(255, 255, 255, 0.35);
    box-shadow: 0 6px 18px rgba(41, 37, 36, 0.16);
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

/* Metric cards with neutral top accent bars */
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e7e5e4;
    border-top: 4px solid #57534e;
    border-radius: 14px;
    padding: 0.9rem 1.05rem;
    box-shadow: 0 4px 12px rgba(41, 37, 36, 0.05);
}
div[data-testid="column"]:nth-of-type(4n+1) div[data-testid="stMetric"] {
    border-top-color: #57534e;
}
div[data-testid="column"]:nth-of-type(4n+2) div[data-testid="stMetric"] {
    border-top-color: #78716c;
}
div[data-testid="column"]:nth-of-type(4n+3) div[data-testid="stMetric"] {
    border-top-color: #a8a29e;
}
div[data-testid="column"]:nth-of-type(4n+4) div[data-testid="stMetric"] {
    border-top-color: #c4bfba;
}
div[data-testid="stMetric"] label {
    color: #57534e !important;
    font-weight: 600 !important;
}

/* Neutral status chips */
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
    box-shadow: 0 2px 6px rgba(41, 37, 36, 0.05);
}
.status-chip:nth-child(4n+1) {
    background: #f5f5f4;
    border-color: #d6d3d1;
    color: #44403c;
}
.status-chip:nth-child(4n+2) {
    background: #efedeb;
    border-color: #d0ccc8;
    color: #44403c;
}
.status-chip:nth-child(4n+3) {
    background: #f5f5f4;
    border-color: #d6d3d1;
    color: #44403c;
}
.status-chip:nth-child(4n+4) {
    background: #efedeb;
    border-color: #d0ccc8;
    color: #44403c;
}

/* File uploader card */
section[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(135deg, #ffffff 0%, #f5f5f4 100%);
    border: 2px dashed #a8a29e;
    border-radius: 14px;
}
section[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #57534e;
    background: linear-gradient(135deg, #f5f5f4 0%, #efedeb 100%);
}

/* Tabs polish */
button[data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    font-weight: 600;
    color: #78716c;
    padding: 0.45rem 0.9rem;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #292524 !important;
    background: rgba(41, 37, 36, 0.06);
}

/* Expanders polish */
details[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #e7e5e4;
    border-radius: 14px;
    box-shadow: 0 2px 8px rgba(41, 37, 36, 0.04);
}

/* Neutral primary button */
button[kind="primary"] {
    background: linear-gradient(90deg, #44403c 0%, #4e4945 52%, #57534e 100%) !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    color: #ffffff !important;
    box-shadow: 0 6px 16px rgba(41, 37, 36, 0.18) !important;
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

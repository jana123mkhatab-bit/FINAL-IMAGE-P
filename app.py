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
/* Global typography & spacing */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1260px;
}

/* Hero banner */
.forensic-hero {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.92) 0%, rgba(15, 23, 42, 0.96) 100%);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 1.35rem 1.6rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
}
.forensic-hero h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
}
.forensic-hero p {
    margin: 0;
    color: #cbd5e1;
    font-size: 0.95rem;
    line-height: 1.5;
}

/* Verdict banner pills */
.verdict-card {
    border-radius: 12px;
    padding: 1.1rem 1.35rem;
    margin: 0.75rem 0 1rem 0;
    border-left: 5px solid;
}
.verdict-clean {
    background: rgba(16, 185, 129, 0.12);
    border-color: #10b981;
}
.verdict-suspicious {
    background: rgba(239, 68, 68, 0.13);
    border-color: #ef4444;
}
.verdict-inconclusive {
    background: rgba(245, 158, 11, 0.13);
    border-color: #f59e0b;
}
.verdict-title {
    font-size: 1.1rem;
    font-weight: 700;
    margin-bottom: 0.25rem;
}
.verdict-desc {
    font-size: 0.92rem;
    opacity: 0.9;
    margin: 0;
}

/* Sidebar brand badge */
.sidebar-brand {
    padding: 0.75rem 0.9rem;
    border-radius: 10px;
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.16), rgba(99, 102, 241, 0.12));
    border: 1px solid rgba(99, 102, 241, 0.28);
    margin-bottom: 0.85rem;
}
.sidebar-brand-title {
    font-weight: 700;
    font-size: 1.02rem;
    margin: 0;
}
.sidebar-brand-sub {
    font-size: 0.78rem;
    opacity: 0.78;
    margin: 0.15rem 0 0 0;
}

/* Styled metric containers */
div[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 10px;
    padding: 0.75rem 0.95rem;
}

/* Status chips */
.status-row {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-top: 0.65rem;
}
.status-chip {
    font-size: 0.76rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.14);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #e2e8f0;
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

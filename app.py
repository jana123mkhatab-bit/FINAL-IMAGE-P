"""Unified Image & Video Forgery Detection Streamlit Application.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from image_app import render_image_forgery_app
from video_app import render_video_forgery_app, run_analysis_pipeline

__all__ = ["run_analysis_pipeline", "main"]


def main() -> None:
    st.set_page_config(page_title="Image & Video Forgery Detection", layout="wide")

    mode = st.sidebar.radio(
        "Detection Mode",
        ["Image Forgery Detection", "Video Forgery Detection"],
        index=0,
    )
    st.sidebar.divider()

    if mode == "Image Forgery Detection":
        render_image_forgery_app()
    else:
        render_video_forgery_app()


if __name__ == "__main__":
    main()

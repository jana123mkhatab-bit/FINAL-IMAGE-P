"""Streamlit UI for Traditional Computer Vision Video Forgery Detection.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any, Dict, Union

import streamlit as st

from reporting import PipelineConfig, VideoForensicsPipeline


def run_analysis_pipeline(
    video_path: Union[str, Path],
    cfg: PipelineConfig,
    output_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Run the classical computer-vision pipeline used by the Streamlit UI."""
    return VideoForensicsPipeline(cfg).analyze(video_path, output_dir=output_dir)


def _format_metric(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.5f}"
    return str(val)


def main() -> None:
    st.set_page_config(page_title="Video Forgery Detection (Classical CV)", layout="wide")

    st.title("Video Forgery Detection — Traditional Computer Vision")
    st.caption(
        "Uses classical image processing and computer vision only (no CNNs, RNNs, Transformers, "
        "or pretrained deep-learning models). Findings are forensic indicators to investigate—not "
        "absolute proof of forgery."
    )

    with st.sidebar:
        st.header("Analysis Settings")
        sample_every = st.slider("Sample interval (seconds)", 0.1, 2.0, 0.5, 0.1)
        max_frames = st.slider("Max sampled frames", 10, 120, 40, 5)
        frame_scan_limit = st.slider("Temporal scan limit (frames)", 100, 1500, 600, 100)
        cm_feature = st.selectbox("Copy-move feature descriptor", ["sift", "orb"])
        enable_spatial = st.checkbox("Spatial analysis (Splicing & Copy-Move)", value=True)
        enable_temporal = st.checkbox("Temporal analysis (Frame & Optical Flow)", value=True)
        enable_ai_face = st.checkbox("AI / Face analysis (Handcrafted features)", value=True)

    uploaded = st.file_uploader(
        "Upload a video file", type=["mp4", "avi", "mov", "mkv", "webm"]
    )

    if uploaded is not None:
        if st.button("Run Forensic Analysis", type="primary"):
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                video_file = tmp_path / uploaded.name
                video_file.write_bytes(uploaded.getbuffer())

                out_dir = Path("reports") / video_file.stem
                cfg = PipelineConfig(
                    sample_every_sec=sample_every,
                    max_sampled_frames=max_frames,
                    frame_scan_limit=frame_scan_limit,
                    copy_move_feature=cm_feature,
                    enable_spatial=enable_spatial,
                    enable_temporal=enable_temporal,
                    enable_ai_face=enable_ai_face,
                    save_visualizations=True,
                )

                with st.spinner("Running classical computer-vision detectors..."):
                    report = run_analysis_pipeline(video_file, cfg, out_dir)

                dec = report["decision"]
                overall = dec["overall_classification"]
                if overall == "Potentially manipulated":
                    st.warning(f"**Overall Result:** {overall}\n\n{dec['rationale']}")
                elif overall == "Inconclusive":
                    st.info(f"**Overall Result:** {overall}\n\n{dec['rationale']}")
                else:
                    st.success(f"**Overall Result:** {overall}\n\n{dec['rationale']}")

                st.caption(dec.get("note", ""))

                # Per-category verdicts
                cat_summary = dec.get("category_summary", {})
                if cat_summary:
                    st.subheader("Per-Category Verdicts")
                    labels = {
                        "spatial": "Spatial Manipulation",
                        "temporal": "Temporal Manipulation",
                        "ai_face": "AI / Face Manipulation",
                    }
                    cols = st.columns(len(cat_summary))
                    for col, (cat_key, info) in zip(cols, cat_summary.items()):
                        col.metric(
                            labels.get(cat_key, cat_key),
                            info.get("status", "Inconclusive"),
                            delta=f"indicator: {info.get('max_indicator_score', 0.0)}",
                            delta_color="off",
                        )

                if report.get("metadata"):
                    meta = report["metadata"]
                    st.subheader("Video Metadata")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Resolution", f"{meta['width']}x{meta['height']}")
                    c2.metric("FPS", f"{meta['fps']}")
                    c3.metric("Duration", f"{meta['duration_sec']} s")
                    c4.metric("Codec / Bitrate", f"{meta['codec']} ({meta['bitrate_kbps']} kbps)")

                st.subheader("Detector Breakdown")
                for det in report.get("detectors", []):
                    with st.expander(
                        f"[{det['category'].upper()}] {det['detector_name']} — {det['status']} "
                        f"(uncalibrated indicator: {det['indicator_score']})",
                        expanded=(det["category"] == "ai_face" or det["status"] == "Potentially manipulated"),
                    ):
                        st.write(det["summary"])
                        metrics = det.get("metrics") or {}

                        # Dedicated handcrafted feature breakdown for AI/Face manipulation
                        if det["category"] == "ai_face":
                            st.markdown("**Handcrafted Feature Breakdown (Uncalibrated Classical Indicators)**")
                            f1, f2, f3, f4 = st.columns(4)
                            f1.metric("lap_var_ratio_mean", _format_metric(metrics.get("lap_var_ratio_mean")))
                            f2.metric("log_fft_high_ratio_mean", _format_metric(metrics.get("log_fft_high_ratio_mean")))
                            f3.metric("log_fft_high_ratio_std", _format_metric(metrics.get("log_fft_high_ratio_std")))
                            f4.metric("face_flow_jitter_std", _format_metric(metrics.get("face_flow_jitter_std")))

                            thrs = metrics.get("thresholds") or {}
                            if thrs:
                                st.caption(
                                    f"Composite indicator: {det['indicator_score']} | "
                                    f"Inconclusive band: [{thrs.get('low_threshold')}, {thrs.get('high_threshold')}) | "
                                    f"Backend: {metrics.get('detector_backend', 'unknown')} | "
                                    f"Valid face pairs: {metrics.get('valid_face_pairs', 0)}"
                                )

                        if det.get("findings"):
                            st.dataframe(det["findings"], use_container_width=True)
                        if det.get("limitations"):
                            st.markdown("**Known limitations:**")
                            for lim in det["limitations"]:
                                st.markdown(f"- {lim}")

                if report.get("temporal_plot_path") and Path(report["temporal_plot_path"]).exists():
                    st.subheader("Temporal Diagnostics")
                    st.image(report["temporal_plot_path"])

                if report.get("evidence_files"):
                    st.subheader("Extracted Suspicious Frames & Visual Overlays")
                    cols = st.columns(2)
                    for idx, ev in enumerate(report["evidence_files"]):
                        if Path(ev["image_path"]).exists():
                            cols[idx % 2].image(
                                ev["image_path"],
                                caption=(
                                    f"{ev['detector']} | Frame {ev['frame_index']} "
                                    f"(t={ev['timestamp_sec']}s) — {ev['reason']}"
                                ),
                            )

                st.subheader("Download Reports")
                json_bytes = json.dumps(report, indent=2, default=str).encode("utf-8")
                st.download_button(
                    "Download JSON Report",
                    data=json_bytes,
                    file_name=f"{video_file.stem}_report.json",
                    mime="application/json",
                )
                html_file = out_dir / "report.html"
                if html_file.exists():
                    st.download_button(
                        "Download HTML Report",
                        data=html_file.read_bytes(),
                        file_name=f"{video_file.stem}_report.html",
                        mime="text/html",
                    )


if __name__ == "__main__":
    main()

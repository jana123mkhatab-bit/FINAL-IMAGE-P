"""Video Forgery Detection UI module (called by the unified app.py)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any, Dict, Union

import streamlit as st

from video_detection.pipeline import PipelineConfig, VideoForensicsPipeline


def run_analysis_pipeline(
    video_path: Union[str, Path],
    cfg: PipelineConfig,
    output_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Run the video forensics pipeline used by the Streamlit UI."""
    return VideoForensicsPipeline(cfg).analyze(video_path, output_dir=output_dir)


def _format_metric(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def render_video_forgery_app() -> None:
    """Render the Video Forgery Detection Streamlit interface."""
    st.markdown(
        """
        <div class="forensic-hero">
            <h1>🎬 Video Forgery Detection &amp; Forensics</h1>
            <p>
                Combines <strong>EfficientNet-B0 ONNX + YuNet</strong> face-manipulation detection with
                classical <strong>Copy-Move</strong> (SIFT/ORB + RANSAC) and <strong>Temporal Frame Manipulation</strong> checks.
            </p>
            <div class="status-row">
                <span class="status-chip">EfficientNet-B0 ONNX</span>
                <span class="status-chip">OpenCV YuNet Faces</span>
                <span class="status-chip">Copy-Move RANSAC</span>
                <span class="status-chip">Temporal Diff &amp; dHash</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Video Settings")
        sample_every = st.slider("Sample interval (seconds)", 0.1, 2.0, 0.5, 0.1)
        max_frames = st.slider("Max sampled frames", 10, 120, 40, 5)
        frame_scan_limit = st.slider("Temporal scan limit (frames)", 100, 1500, 600, 100)
        cm_feature = st.selectbox("Copy-move descriptor", ["sift", "orb"])
        st.markdown("**Active Detectors**")
        enable_spatial = st.checkbox("Spatial (Copy-Move)", value=True)
        enable_temporal = st.checkbox("Temporal (Frame Manipulation)", value=True)
        enable_ai_face = st.checkbox("AI / Face (EfficientNet-B0 ONNX)", value=True)

    samples_dir = Path(__file__).resolve().parent.parent / "samples"
    sample_videos = (
        sorted(p for p in samples_dir.glob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"})
        if samples_dir.exists()
        else []
    )

    col_up, col_sample = st.columns([2.2, 1])
    uploaded = col_up.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv", "webm"])
    selected_sample = col_sample.selectbox("Or try a sample video", ["-"] + [p.name for p in sample_videos])

    video_source_name: str | None = None
    video_bytes: bytes | None = None
    if uploaded is not None:
        video_source_name = uploaded.name
        video_bytes = bytes(uploaded.getbuffer())
    elif selected_sample != "-":
        video_source_name = selected_sample
        video_bytes = (samples_dir / selected_sample).read_bytes()

    if video_bytes is None or video_source_name is None:
        st.info("Upload a video above (or select a sample from `samples/`) to run forensic analysis.")
        return

    if st.button("🚀 Run Forensic Analysis", type="primary", use_container_width=True):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            video_file = tmp_path / video_source_name
            video_file.write_bytes(video_bytes)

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

            with st.spinner("Analyzing video frames, temporal continuity, and facial integrity..."):
                report = run_analysis_pipeline(video_file, cfg, out_dir)

            dec = report["decision"]
            overall = dec["overall_classification"]
            if overall == "Potentially manipulated":
                css_cls, icon = "verdict-suspicious", "🚨"
            elif overall == "Inconclusive":
                css_cls, icon = "verdict-inconclusive", "⚠️"
            else:
                css_cls, icon = "verdict-clean", "✅"

            st.markdown(
                f"""
                <div class="verdict-card {css_cls}">
                    <div class="verdict-title">{icon} Overall Result: {overall}</div>
                    <p class="verdict-desc">{dec['rationale']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            tab_sum, tab_det, tab_vis, tab_exp = st.tabs(
                ["📊 Summary", "🔍 Detector Breakdown", "🖼️ Visual Evidence", "📥 Export Reports"]
            )

            with tab_sum:
                cat_summary = dec.get("category_summary", {})
                if cat_summary:
                    st.subheader("Per-Category Verdicts")
                    labels = {
                        "spatial": "Spatial (Copy-Move)",
                        "temporal": "Temporal (Frames)",
                        "ai_face": "AI / Face Manipulation",
                    }
                    cols = st.columns(len(cat_summary))
                    for col, (cat_key, info) in zip(cols, cat_summary.items()):
                        col.metric(
                            labels.get(cat_key, cat_key),
                            info.get("status", "Inconclusive"),
                            delta=f"score: {info.get('max_indicator_score', 0.0)}",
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
                st.caption(f"Total runtime: {report.get('runtime_sec', '?')} s — {dec.get('note', '')}")

            with tab_det:
                for det in report.get("detectors", []):
                    with st.expander(
                        f"[{det['category'].upper()}] {det['detector_name']} — {det['status']} "
                        f"(score: {det['indicator_score']})",
                        expanded=(det["category"] == "ai_face" or det["status"] == "Potentially manipulated"),
                    ):
                        st.write(det["summary"])
                        metrics = det.get("metrics") or {}
                        if det["category"] == "ai_face":
                            f1, f2, f3, f4 = st.columns(4)
                            f1.metric("EfficientNet Prob", _format_metric(metrics.get("efficientnet_mean_prob")))
                            f2.metric("Laplacian Ratio", _format_metric(metrics.get("lap_var_ratio_mean")))
                            f3.metric("FFT High Ratio", _format_metric(metrics.get("log_fft_high_ratio_mean")))
                            f4.metric("Face Detector", _format_metric(metrics.get("detector_backend")))
                            thrs = metrics.get("thresholds") or {}
                            if thrs:
                                st.caption(
                                    f"Inconclusive band: [{thrs.get('low_threshold')}, {thrs.get('high_threshold')}) | "
                                    f"Active branch: {metrics.get('active_branch', 'unknown')}"
                                )
                        if det.get("findings"):
                            st.dataframe(det["findings"], use_container_width=True)
                        if det.get("limitations"):
                            st.markdown("**Known limitations:**")
                            for lim in det["limitations"]:
                                st.markdown(f"- {lim}")

            with tab_vis:
                if report.get("temporal_plot_path") and Path(report["temporal_plot_path"]).exists():
                    st.subheader("Temporal Diagnostics")
                    st.image(report["temporal_plot_path"], use_container_width=True)
                if report.get("evidence_files"):
                    st.subheader("Flagged Evidence Frames")
                    cols = st.columns(2)
                    for idx, ev in enumerate(report["evidence_files"]):
                        if Path(ev["image_path"]).exists():
                            cols[idx % 2].image(
                                ev["image_path"],
                                caption=f"{ev['detector']} | Frame {ev['frame_index']} (t={ev['timestamp_sec']}s) — {ev['reason']}",
                                use_container_width=True,
                            )
                else:
                    st.info("No suspicious evidence frames were flagged for this video.")

            with tab_exp:
                st.subheader("Download Structured Reports")
                json_bytes = json.dumps(report, indent=2, default=str).encode("utf-8")
                c_dl1, c_dl2 = st.columns(2)
                c_dl1.download_button(
                    "📄 Download JSON Report",
                    data=json_bytes,
                    file_name=f"{video_file.stem}_report.json",
                    mime="application/json",
                    use_container_width=True,
                )
                html_file = out_dir / "report.html"
                if html_file.exists():
                    c_dl2.download_button(
                        "🌐 Download HTML Report",
                        data=html_file.read_bytes(),
                        file_name=f"{video_file.stem}_report.html",
                        mime="text/html",
                        use_container_width=True,
                    )

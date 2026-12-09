"""Decision logic, shared analysis pipeline, and JSON/HTML report generation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import cv2
import numpy as np

from detection import (
    STATUS_CLEAN,
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    DetectorResult,
    analyze_ai_face_manipulation,
    analyze_copy_move,
    analyze_frame_manipulation,
    analyze_splicing,
    analyze_temporal_consistency,
)
from video_processing import (
    ExtractionConfig,
    extract_frames,
    extract_metadata,
    validate_video,
)

from .evidence_visualization import save_finding_visualizations, save_temporal_plot


@dataclass
class PipelineConfig:
    """Configurable parameters for the end-to-end classical analysis pipeline."""

    sample_every_sec: float = 0.5
    max_sampled_frames: int = 40
    frame_scan_limit: int = 600
    copy_move_feature: str = "sift"
    enable_spatial: bool = True
    enable_temporal: bool = True
    enable_ai_face: bool = True
    save_visualizations: bool = True


def combine_detector_results(results: Sequence[DetectorResult]) -> Dict[str, Any]:
    """Combine independent detector outcomes into a cautious video-level verdict.

    - Never treats a single weak/inconclusive detector as proof of manipulation.
    - Reports separate category summaries alongside the overall verdict.
    """
    by_category: Dict[str, List[DetectorResult]] = {
        "spatial": [],
        "temporal": [],
        "ai_face": [],
    }
    for r in results:
        by_category.setdefault(r.category, []).append(r)

    category_summary: Dict[str, Dict[str, Any]] = {}
    for cat, items in by_category.items():
        if not items:
            category_summary[cat] = {
                "status": STATUS_INCONCLUSIVE,
                "max_indicator_score": 0.0,
                "detectors_run": 0,
            }
            continue
        statuses = [i.status for i in items]
        if STATUS_SUSPICIOUS in statuses:
            cat_status = STATUS_SUSPICIOUS
        elif all(s == STATUS_INCONCLUSIVE for s in statuses):
            cat_status = STATUS_INCONCLUSIVE
        else:
            cat_status = STATUS_CLEAN
        category_summary[cat] = {
            "status": cat_status,
            "max_indicator_score": round(max(i.indicator_score for i in items), 4),
            "detectors_run": len(items),
        }

    suspicious = [r for r in results if r.status == STATUS_SUSPICIOUS]
    inconclusive = [r for r in results if r.status == STATUS_INCONCLUSIVE]

    if suspicious:
        overall = STATUS_SUSPICIOUS
        triggered = ", ".join(r.detector_name for r in suspicious)
        rationale = (
            f"Manipulation indicators flagged by: {triggered}. "
            "These are classical forensic indicators to investigate, not absolute proof."
        )
    elif len(inconclusive) == len(results) or (len(inconclusive) >= 2 and len(results) <= 3):
        overall = STATUS_INCONCLUSIVE
        rationale = (
            "Available detectors returned inconclusive results (e.g., too few frames or "
            "undetected faces); unable to make a reliable determination."
        )
    else:
        overall = STATUS_CLEAN
        rationale = (
            "No consistent classical manipulation indicators were triggered across the "
            "evaluated spatial and temporal checks."
        )

    return {
        "overall_classification": overall,
        "rationale": rationale,
        "category_summary": category_summary,
        "note": (
            "All scores are uncalibrated classical indicator measurements, not calibrated "
            "probabilities or definitive proof of authenticity or forgery."
        ),
    }


class VideoForensicsPipeline:
    """End-to-end traditional computer-vision video forgery analysis pipeline."""

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()

    def analyze(
        self,
        video_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Validate, analyze, visualize, and build a structured forensic report."""
        t0 = time.perf_counter()
        p = Path(video_path)
        validation = validate_video(p)

        if not validation.is_valid:
            return {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "video_path": str(p),
                "validation": validation.to_dict(),
                "metadata": None,
                "decision": {
                    "overall_classification": STATUS_INCONCLUSIVE,
                    "rationale": f"Video failed validation: {validation.error}",
                    "category_summary": {},
                    "note": "Analysis was not performed on an unreadable or unsupported file.",
                },
                "detectors": [],
                "suspicious_frames": [],
                "evidence_files": [],
                "runtime_sec": round(time.perf_counter() - t0, 3),
            }

        metadata = extract_metadata(p)
        ext_cfg = ExtractionConfig(
            sample_every_sec=self.config.sample_every_sec,
            max_frames=self.config.max_sampled_frames,
        )
        sampled_frames = extract_frames(p, config=ext_cfg, metadata=metadata)
        frames_by_idx: Dict[int, np.ndarray] = {
            f.frame_index: f.image for f in sampled_frames if f.image is not None
        }

        results: List[DetectorResult] = []
        if self.config.enable_spatial:
            results.append(analyze_splicing(sampled_frames))
            results.append(
                analyze_copy_move(
                    sampled_frames,
                    video_path=p,
                    fps=metadata.fps,
                    feature_type=self.config.copy_move_feature,
                )
            )
        if self.config.enable_temporal:
            results.append(
                analyze_frame_manipulation(
                    p, fps=metadata.fps, max_frames=self.config.frame_scan_limit
                )
            )
            results.append(analyze_temporal_consistency(sampled_frames))
        if self.config.enable_ai_face:
            results.append(analyze_ai_face_manipulation(sampled_frames, video_path=p))

        decision = combine_detector_results(results)

        # Collect suspicious frame timestamps across all detectors
        suspicious_frames = []
        missing_indices = set()
        for r in results:
            for f in r.findings:
                suspicious_frames.append(f.to_dict())
                if f.frame_index not in frames_by_idx:
                    missing_indices.add(f.frame_index)

        # Targeted extraction for temporal-only findings so evidence thumbnails can be saved
        if missing_indices and output_dir is not None and self.config.save_visualizations:
            extra = extract_frames(
                p, target_indices=sorted(missing_indices)[:12], metadata=metadata
            )
            for rec in extra:
                if rec.image is not None:
                    frames_by_idx[rec.frame_index] = rec.image

        evidence_files: List[Dict[str, object]] = []
        temporal_plot_path: Optional[str] = None
        if output_dir is not None and self.config.save_visualizations:
            out = Path(output_dir)
            evidence_files = save_finding_visualizations(
                frames_by_idx, results, out / "evidence_frames"
            )
            diff_series = None
            flow_series = None
            for r in results:
                if "pixel_diff_series" in r.metrics:
                    diff_series = r.metrics["pixel_diff_series"]
                if "flow_magnitude_series" in r.metrics:
                    flow_series = r.metrics["flow_magnitude_series"]
            temporal_plot_path = save_temporal_plot(
                diff_series, flow_series, out / "temporal_diagnostics.png"
            )

        report: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "video_path": str(p),
            "validation": validation.to_dict(),
            "metadata": metadata.to_dict(),
            "decision": decision,
            "detectors": [r.to_dict() for r in results],
            "suspicious_frames": suspicious_frames,
            "evidence_files": evidence_files,
            "temporal_plot_path": temporal_plot_path,
            "runtime_sec": round(time.perf_counter() - t0, 3),
        }

        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            save_json_report(report, out / "report.json")
            save_html_report(report, out / "report.html")

        return report


def save_json_report(report: Dict[str, Any], path: Union[str, Path]) -> str:
    """Write the analysis report to a JSON file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    return str(p)


def save_html_report(report: Dict[str, Any], path: Union[str, Path]) -> str:
    """Write a human-readable HTML summary report."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    dec = report.get("decision", {})
    meta = report.get("metadata") or {}
    detectors = report.get("detectors", [])
    evidence = report.get("evidence_files", [])

    det_rows = []
    for d in detectors:
        lims = "".join(f"<li>{html.escape(l)}</li>" for l in d.get("limitations", []))
        det_rows.append(
            f"<tr>"
            f"<td>{html.escape(str(d.get('category', '')))}</td>"
            f"<td>{html.escape(str(d.get('detector_name', '')))}</td>"
            f"<td><strong>{html.escape(str(d.get('status', '')))}</strong></td>"
            f"<td>{d.get('indicator_score', 0.0)}</td>"
            f"<td>{html.escape(str(d.get('summary', '')))}<ul>{lims}</ul></td>"
            f"</tr>"
        )

    ev_blocks = []
    for ev in evidence:
        rel_img = Path(str(ev["image_path"])).name
        ev_blocks.append(
            f"<div style='display:inline-block;margin:8px;vertical-align:top;max-width:340px;'>"
            f"<img src='evidence_frames/{html.escape(rel_img)}' style='max-width:320px;border:1px solid #ccc;'/><br/>"
            f"<small><strong>{html.escape(str(ev['detector']))}</strong> — Frame {ev['frame_index']} "
            f"(t={ev['timestamp_sec']}s): {html.escape(str(ev['reason']))}</small></div>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Video Forgery Detection Report</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 24px; color: #222; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
  th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f4f4f4; }}
  .banner {{ padding: 12px 16px; background: #f8f9fa; border-left: 5px solid #333; margin-bottom: 16px; }}
  .disclaimer {{ font-size: 0.9em; color: #555; }}
</style>
</head>
<body>
  <h1>Video Forgery Detection Report (Traditional CV)</h1>
  <div class="banner">
    <p><strong>Overall Result:</strong> {html.escape(str(dec.get('overall_classification', 'Inconclusive')))}</p>
    <p>{html.escape(str(dec.get('rationale', '')))}</p>
    <p class="disclaimer">{html.escape(str(dec.get('note', '')))}</p>
  </div>
  <h2>Video Metadata</h2>
  <ul>
    <li><strong>File:</strong> {html.escape(str(meta.get('filename', report.get('video_path', ''))))}</li>
    <li><strong>Resolution:</strong> {meta.get('width', '?')} x {meta.get('height', '?')}</li>
    <li><strong>FPS / Frames / Duration:</strong> {meta.get('fps', '?')} fps | {meta.get('frame_count', '?')} frames | {meta.get('duration_sec', '?')} s</li>
    <li><strong>Codec / Bitrate:</strong> {html.escape(str(meta.get('codec', 'unknown')))} | {meta.get('bitrate_kbps', '?')} kbps</li>
    <li><strong>Runtime:</strong> {report.get('runtime_sec', '?')} s</li>
  </ul>
  <h2>Detector Results</h2>
  <table>
    <thead><tr><th>Category</th><th>Detector</th><th>Status</th><th>Indicator Score*</th><th>Summary &amp; Limitations</th></tr></thead>
    <tbody>{''.join(det_rows)}</tbody>
  </table>
  <p class="disclaimer">*Indicator scores are uncalibrated classical measurements, not probabilities.</p>
  <h2>Evidence Visualizations</h2>
  <div>{''.join(ev_blocks) if ev_blocks else '<p>No flagged evidence frames saved.</p>'}</div>
</body>
</html>"""

    p.write_text(doc, encoding="utf-8")
    return str(p)

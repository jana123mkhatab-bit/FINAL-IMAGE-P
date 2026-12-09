"""Evidence visualization utilities (overlays, keypoint matches, temporal plots)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detection import DetectorResult, FrameFinding


def overlay_heatmap(bgr: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay a 2D anomaly heatmap on a BGR frame."""
    hm = heatmap.astype(np.float32)
    h_min, h_max = float(hm.min()), float(hm.max())
    if h_max > h_min:
        norm = (hm - h_min) / (h_max - h_min)
    else:
        norm = np.zeros_like(hm)
    if norm.shape[:2] != bgr.shape[:2]:
        norm = cv2.resize(norm, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 1.0 - alpha, colored, alpha, 0)


def overlay_copy_move(
    bgr: np.ndarray,
    mask: Optional[np.ndarray] = None,
    matches: Optional[Sequence[Tuple[Sequence[float], Sequence[float]]]] = None,
) -> np.ndarray:
    """Visualize candidate copy-move region hull and RANSAC-verified keypoint pairs."""
    vis = bgr.copy()
    if mask is not None and mask.shape[:2] == bgr.shape[:2]:
        tint = np.zeros_like(vis)
        tint[:, :, 2] = 255  # red tint
        m = mask > 0
        vis[m] = cv2.addWeighted(vis[m], 0.65, tint[m], 0.35, 0)

    if matches:
        for src, dst in list(matches)[:80]:
            p1 = (int(round(src[0])), int(round(src[1])))
            p2 = (int(round(dst[0])), int(round(dst[1])))
            cv2.circle(vis, p1, 3, (0, 255, 0), -1)
            cv2.circle(vis, p2, 3, (0, 165, 255), -1)
            cv2.line(vis, p1, p2, (255, 255, 0), 1)
    return vis


def overlay_bbox(
    bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str = "Flagged ROI",
) -> np.ndarray:
    """Draw a labelled bounding box on a BGR frame."""
    vis = bgr.copy()
    x, y, w, h = bbox
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(
        vis,
        label,
        (x, max(16, y - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )
    return vis


def render_finding_image(bgr: np.ndarray, finding: FrameFinding) -> np.ndarray:
    """Render the appropriate visual overlay for a finding."""
    if finding.mask is not None or finding.matches:
        vis = overlay_copy_move(bgr, finding.mask, finding.matches)
    elif finding.heatmap is not None:
        vis = overlay_heatmap(bgr, finding.heatmap)
    elif finding.bbox is not None:
        vis = overlay_bbox(bgr, finding.bbox, label=f"{finding.method} ({finding.indicator_score:.2f})")
    else:
        vis = bgr.copy()

    header = f"Frame {finding.frame_index} | t={finding.timestamp_sec:.2f}s | {finding.method}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 24), (20, 20, 20), -1)
    cv2.putText(
        vis,
        header[:80],
        (6, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return vis


def save_finding_visualizations(
    frames_by_index: Dict[int, np.ndarray],
    detector_results: Sequence[DetectorResult],
    out_dir: Union[str, Path],
    max_per_detector: int = 4,
) -> List[Dict[str, object]]:
    """Save evidence frames and overlays for top findings per detector."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: List[Dict[str, object]] = []

    for res in detector_results:
        top_findings = sorted(
            res.findings, key=lambda f: f.indicator_score, reverse=True
        )[:max_per_detector]
        for f in top_findings:
            img = frames_by_index.get(f.frame_index)
            if img is None:
                continue
            rendered = render_finding_image(img, f)
            fname = f"{res.detector_name}_frame_{f.frame_index:06d}.png"
            fp = out / fname
            cv2.imwrite(str(fp), rendered)
            saved.append(
                {
                    "detector": res.detector_name,
                    "frame_index": f.frame_index,
                    "timestamp_sec": f.timestamp_sec,
                    "image_path": str(fp),
                    "localization_supported": f.localization_supported,
                    "reason": f.reason,
                }
            )
    return saved


def save_temporal_plot(
    pixel_diff_series: Optional[Sequence[float]],
    flow_series: Optional[Sequence[float]],
    out_path: Union[str, Path],
) -> Optional[str]:
    """Save a diagnostic temporal plot for frame differences and optical flow."""
    has_diff = pixel_diff_series is not None and len(pixel_diff_series) > 0
    has_flow = flow_series is not None and len(flow_series) > 0
    if not has_diff and not has_flow:
        return None

    n_rows = int(has_diff) + int(has_flow)
    fig, axes = plt.subplots(n_rows, 1, figsize=(10, 3.2 * n_rows), squeeze=False)
    row = 0
    if has_diff:
        ax = axes[row, 0]
        ax.plot(range(1, len(pixel_diff_series) + 1), pixel_diff_series, color="#1f77b4", lw=1.2)
        ax.set_title("Consecutive Frame Mean Absolute Difference")
        ax.set_xlabel("Frame Index")
        ax.set_ylabel("Mean Abs Diff")
        ax.grid(alpha=0.3)
        row += 1
    if has_flow:
        ax = axes[row, 0]
        ax.plot(range(1, len(flow_series) + 1), flow_series, color="#d62728", lw=1.2)
        ax.set_title("Dense Optical Flow Mean Magnitude")
        ax.set_xlabel("Sampled Frame Pair")
        ax.set_ylabel("Mean Flow (px)")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=120)
    plt.close(fig)
    return str(out)

"""Classical dense optical-flow analysis (Farneback) for motion consistency."""

from __future__ import annotations

from typing import Dict, List, Sequence

import cv2
import numpy as np


def compute_dense_optical_flow(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    resize_width: int = 320,
) -> Dict[str, float]:
    """Compute Farneback dense optical flow summary between two consecutive frames."""
    g1 = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY) if prev_bgr.ndim == 3 else prev_bgr
    g2 = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY) if curr_bgr.ndim == 3 else curr_bgr

    h, w = g1.shape[:2]
    if resize_width and w > resize_width:
        scale = resize_width / float(w)
        nh = max(16, int(round(h * scale)))
        g1 = cv2.resize(g1, (resize_width, nh), interpolation=cv2.INTER_AREA)
        g2 = cv2.resize(g2, (resize_width, nh), interpolation=cv2.INTER_AREA)

    flow = cv2.calcOpticalFlowFarneback(
        g1,
        g2,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    mean_vx = float(flow[..., 0].mean())
    mean_vy = float(flow[..., 1].mean())
    coherence = float(np.hypot(mean_vx, mean_vy) / (float(mag.mean()) + 1e-6))

    return {
        "flow_mean_mag": round(float(mag.mean()), 4),
        "flow_p95_mag": round(float(np.percentile(mag, 95)), 4),
        "flow_std_mag": round(float(mag.std()), 4),
        "flow_coherence": round(coherence, 4),
        "flow_mean_vx": round(mean_vx, 4),
        "flow_mean_vy": round(mean_vy, 4),
    }


def flow_motion_series(
    frames: Sequence[np.ndarray],
    resize_width: int = 320,
) -> List[Dict[str, float]]:
    """Compute pairwise optical-flow statistics across an ordered frame sequence."""
    series: List[Dict[str, float]] = []
    for i in range(1, len(frames)):
        stats = compute_dense_optical_flow(frames[i - 1], frames[i], resize_width=resize_width)
        stats["pair_index"] = i
        series.append(stats)
    return series

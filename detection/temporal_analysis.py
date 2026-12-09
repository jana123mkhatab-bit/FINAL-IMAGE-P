"""Optical-flow motion continuity analysis for temporal tampering detection."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd

from analysis import flow_motion_series
from video_processing import FrameRecord

from .evidence import (
    STATUS_CLEAN,
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    DetectorResult,
    FrameFinding,
)


def analyze_temporal_consistency(
    frames: Sequence[FrameRecord],
    z_thresh: float = 4.5,
    min_abs_delta: float = 1.25,
    min_anomalies: int = 2,
    window: int = 9,
    resize_width: int = 320,
) -> DetectorResult:
    """Analyze motion smoothness across frames using Farneback dense optical flow.

    Per Section 5 of the project specification, a single isolated motion spike
    (often caused by natural head movement or brief camera motion) downgrades
    to Inconclusive rather than flagging the video as Potentially manipulated.
    """
    limitations = [
        "Fast camera pans, scene cuts, or sudden subject motion can trigger motion-spike flags.",
        "Large sampling intervals reduce optical-flow accuracy; dense sampling works best.",
        "Single isolated motion spikes are treated as Inconclusive to avoid false positives on natural movement.",
    ]
    valid = [f for f in frames if f.image is not None]
    if len(valid) < 4:
        return DetectorResult(
            category="temporal",
            detector_name="temporal_optical_flow",
            status=STATUS_INCONCLUSIVE,
            indicator_score=0.0,
            summary="Too few frames (<4) to evaluate optical-flow motion continuity.",
            limitations=limitations,
        )

    series = flow_motion_series([f.image for f in valid], resize_width=resize_width)
    mags = np.asarray([s["flow_mean_mag"] for s in series], dtype=np.float32)

    s_mag = pd.Series(mags)
    med = s_mag.rolling(window, center=True, min_periods=3).median().to_numpy()
    raw_mad = (
        pd.Series(np.abs(mags - med))
        .rolling(window, center=True, min_periods=3)
        .median()
        .to_numpy()
    )
    # Floor MAD to prevent z-score blowup on low-motion talking-head scenes
    mad = np.maximum(raw_mad, np.maximum(0.12 * med, 0.15))

    findings: List[FrameFinding] = []
    for i, stats in enumerate(series):
        rec = valid[i + 1]
        delta = float(abs(mags[i] - med[i]))
        z = float(delta / (1.4826 * mad[i]))
        if z > z_thresh and delta > max(min_abs_delta, 1.2 * float(med[i])):
            score = min(1.0, z / (z_thresh * 2.5))
            findings.append(
                FrameFinding(
                    frame_index=rec.frame_index,
                    timestamp_sec=rec.timestamp_sec,
                    method="temporal_optical_flow",
                    indicator_score=score,
                    reason=(
                        f"Optical-flow motion discontinuity (mean flow={mags[i]:.2f} px vs "
                        f"local median={med[i]:.2f} px, z={z:.2f})."
                    ),
                    measurements={**stats, "flow_z_score": round(z, 3)},
                    localization_supported=False,
                )
            )

    if len(findings) >= min_anomalies:
        status = STATUS_SUSPICIOUS
        indicator = max(f.indicator_score for f in findings)
        summary = (
            f"Detected {len(findings)} optical-flow motion continuity anomalies "
            f"(>= {min_anomalies} required)."
        )
    elif len(findings) == 1:
        status = STATUS_INCONCLUSIVE
        indicator = round(findings[0].indicator_score * 0.5, 4)
        summary = (
            "Only 1 isolated optical-flow motion spike detected (possible natural head/camera "
            "movement); downgraded to Inconclusive per multi-frame evidence rule."
        )
    else:
        status = STATUS_CLEAN
        indicator = 0.0
        summary = "Optical-flow motion magnitude remained consistent across analyzed frames."

    return DetectorResult(
        category="temporal",
        detector_name="temporal_optical_flow",
        status=status,
        indicator_score=indicator,
        summary=summary,
        findings=findings,
        metrics={
            "frame_pairs_analyzed": len(series),
            "anomalies_count": len(findings),
            "mean_flow_magnitude": round(float(mags.mean()), 4),
            "flow_magnitude_series": [round(float(x), 3) for x in mags],
        },
        limitations=limitations,
    )

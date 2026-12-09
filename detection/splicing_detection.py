"""Classical spatial splicing detection using noise, texture, and color consistency."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from analysis import (
    block_texture_inconsistency,
    frequency_statistics,
    noise_inconsistency_score,
)
from video_processing import FrameRecord

from .evidence import (
    STATUS_CLEAN,
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    DetectorResult,
    FrameFinding,
)


def _block_color_inconsistency(
    bgr: np.ndarray, block_size: int = 48, z_threshold: float = 3.0
) -> Tuple[Dict[str, float], np.ndarray]:
    """Measure local LAB chroma inconsistency across spatial blocks."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    bh = max(1, h // block_size)
    bw = max(1, w // block_size)

    a_grid = np.zeros((bh, bw), dtype=np.float32)
    b_grid = np.zeros((bh, bw), dtype=np.float32)
    for r in range(bh):
        for c in range(bw):
            patch = lab[
                r * block_size : (r + 1) * block_size,
                c * block_size : (c + 1) * block_size,
            ]
            a_grid[r, c] = float(patch[..., 1].std())
            b_grid[r, c] = float(patch[..., 2].std())

    def _z(grid: np.ndarray) -> np.ndarray:
        med = float(np.median(grid))
        mad = float(np.median(np.abs(grid - med))) * 1.4826 + 1e-4
        return np.abs(grid - med) / mad

    z_map = 0.5 * (_z(a_grid) + _z(b_grid))
    heatmap = cv2.resize(z_map.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    return {
        "color_outlier_fraction": round(float((z_map > z_threshold).mean()), 4),
        "color_max_z": round(float(z_map.max()), 4),
    }, heatmap


def analyze_splicing(
    frames: Sequence[FrameRecord],
    noise_z_thresh: float = 4.5,
    outlier_frac_thresh: float = 0.08,
    min_flagged_frames: int = 2,
    block_size: int = 32,
) -> DetectorResult:
    """Analyze frames for spatial splicing cues via noise, texture, and chroma maps."""
    limitations = [
        "Heavy video compression or uniform re-encoding can erase noise-residual differences.",
        "Scenes with naturally mixed sharp/blurred regions (e.g., shallow depth of field) can cause false alarms.",
        "Block-wise anomaly maps are coarse spatial indicators, not pixel-exact masks.",
    ]
    valid_frames = [f for f in frames if f.image is not None]
    if not valid_frames:
        return DetectorResult(
            category="spatial",
            detector_name="splicing_noise_texture_color",
            status=STATUS_INCONCLUSIVE,
            indicator_score=0.0,
            summary="No decodable frames available for splicing analysis.",
            limitations=limitations,
        )

    findings: List[FrameFinding] = []
    frame_scores: List[float] = []
    low_signal_frames = 0

    for rec in valid_frames:
        h, w = rec.image.shape[:2]
        if min(h, w) < 128:
            low_signal_frames += 1
            continue
        noise_m, noise_hm = noise_inconsistency_score(
            rec.image, block_size=block_size, z_threshold=noise_z_thresh
        )
        if noise_m["median_noise_sigma"] < 0.05 and noise_m["noise_max_z"] < noise_z_thresh:
            low_signal_frames += 1
        tex_m, tex_hm = block_texture_inconsistency(
            rec.image, block_size=max(block_size, 48), z_threshold=3.5
        )
        col_m, col_hm = _block_color_inconsistency(
            rec.image, block_size=max(block_size, 48), z_threshold=3.5
        )
        fft_m = frequency_statistics(rec.image)

        # Normalize each cue into a bounded [0, 1] indicator
        n_ind = min(1.0, noise_m["noise_p95_z"] / (noise_z_thresh * 2.0))
        t_ind = min(1.0, tex_m["texture_p95_z"] / 8.0)
        c_ind = min(1.0, col_m["color_max_z"] / 10.0)
        combined_score = 0.55 * n_ind + 0.30 * t_ind + 0.15 * c_ind
        frame_scores.append(combined_score)

        # Require noise inconsistency plus supporting outlier area to reduce false positives
        noise_flagged = (
            noise_m["noise_max_z"] >= noise_z_thresh
            and noise_m["noise_outlier_fraction"] >= outlier_frac_thresh
        )
        multi_cue_flagged = (
            noise_m["noise_p95_z"] >= noise_z_thresh * 0.85
            and tex_m["texture_outlier_fraction"] >= outlier_frac_thresh
        )

        if noise_flagged or multi_cue_flagged:
            combined_hm = 0.6 * noise_hm + 0.25 * tex_hm + 0.15 * col_hm
            reasons = []
            if noise_flagged:
                reasons.append(
                    f"local noise-residual anomaly (max z={noise_m['noise_max_z']:.2f}, "
                    f"outlier area={noise_m['noise_outlier_fraction']:.1%})"
                )
            if multi_cue_flagged:
                reasons.append(
                    f"co-occurring texture divergence (outlier area={tex_m['texture_outlier_fraction']:.1%})"
                )
            findings.append(
                FrameFinding(
                    frame_index=rec.frame_index,
                    timestamp_sec=rec.timestamp_sec,
                    method="splicing_noise_texture_color",
                    indicator_score=combined_score,
                    reason="; ".join(reasons),
                    measurements={**noise_m, **tex_m, **col_m, **fft_m},
                    localization_supported=True,
                    heatmap=combined_hm,
                )
            )

    mean_score = float(np.mean(frame_scores)) if frame_scores else 0.0
    max_score = float(np.max(frame_scores)) if frame_scores else 0.0

    if len(findings) >= min_flagged_frames:
        status = STATUS_SUSPICIOUS
        summary = (
            f"Detected spatial noise/texture inconsistencies in {len(findings)} of "
            f"{len(valid_frames)} sampled frames."
        )
    elif low_signal_frames / max(len(valid_frames), 1) > 0.7:
        status = STATUS_INCONCLUSIVE
        summary = (
            f"{low_signal_frames} of {len(valid_frames)} frames had insufficient resolution or "
            "heavily suppressed noise residuals (possible heavy compression/smoothing); "
            "splicing result is inconclusive."
        )
    elif len(findings) == 1:
        status = STATUS_INCONCLUSIVE
        summary = (
            "Only 1 sampled frame showed elevated noise/texture inconsistency; "
            "insufficient multi-frame support."
        )
    else:
        status = STATUS_CLEAN
        summary = "No consistent spatial noise or texture splicing indicators detected."

    return DetectorResult(
        category="spatial",
        detector_name="splicing_noise_texture_color",
        status=status,
        indicator_score=max_score if status == STATUS_SUSPICIOUS else mean_score,
        summary=summary,
        findings=findings,
        metrics={
            "frames_analyzed": len(valid_frames),
            "flagged_frames": len(findings),
            "mean_indicator_score": round(mean_score, 4),
            "max_indicator_score": round(max_score, 4),
        },
        limitations=limitations,
    )

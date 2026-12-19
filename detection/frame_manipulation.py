"""Frame-level manipulation detection (duplication, drops/cuts, insertion, replacement)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Union

import cv2
import numpy as np
import pandas as pd

from video_processing import compute_color_histogram

from .evidence import (
    STATUS_CLEAN,
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    DetectorResult,
    FrameFinding,
)


def compute_dhash(image: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Compute a 64-bit perceptual difference hash (dHash) for a frame."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (resized[:, 1:] > resized[:, :-1]).ravel()


def analyze_frame_manipulation(
    video_path: Union[str, Path],
    fps: float = 25.0,
    max_frames: int = 600,
    jump_z_thresh: float = 4.5,
    dup_diff_eps: float = 0.25,
    window: int = 15,
) -> DetectorResult:
    """Detect duplicated frames, abrupt frame drops/insertions, and histogram jumps."""
    limitations = [
        "Legitimate hard scene cuts or camera flashes can resemble frame insertion/deletion jumps.",
        "Static tripod shots or deliberate pause/freeze frames can resemble frame duplication.",
        "Frame-level analysis is limited to the first max_frames frames unless configured higher.",
    ]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return DetectorResult(
            category="temporal",
            detector_name="frame_manipulation_diff_hist_dhash",
            status=STATUS_INCONCLUSIVE,
            indicator_score=0.0,
            summary="Could not open video for frame-level manipulation analysis.",
            limitations=limitations,
        )

    prev_gray = None
    prev_hist = None
    prev_hash = None

    pixel_diffs: List[float] = []
    hist_diffs: List[float] = []
    hash_dists: List[int] = []
    small_grays: List[np.ndarray] = []

    frame_count = 0
    while frame_count < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        small_gray = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (128, 128), interpolation=cv2.INTER_AREA
        ).astype(np.float32)
        hist = compute_color_histogram(frame, bins=16, color_space="hsv")
        dhash = compute_dhash(frame)

        if prev_gray is not None:
            pixel_diffs.append(float(np.abs(small_gray - prev_gray).mean()))
            hist_diffs.append(float(np.abs(hist - prev_hist).sum()))
            hash_dists.append(int((dhash != prev_hash).sum()))

        small_grays.append(small_gray)
        prev_gray = small_gray
        prev_hist = hist
        prev_hash = dhash
        frame_count += 1
    cap.release()

    if len(pixel_diffs) < 5:
        return DetectorResult(
            category="temporal",
            detector_name="frame_manipulation_diff_hist_dhash",
            status=STATUS_INCONCLUSIVE,
            indicator_score=0.0,
            summary="Too few frames (<6) for temporal frame-manipulation analysis.",
            limitations=limitations,
        )

    diffs = np.asarray(pixel_diffs, dtype=np.float32)
    hdiffs = np.asarray(hist_diffs, dtype=np.float32)
    hdists = np.asarray(hash_dists, dtype=np.int32)

    s_diff = pd.Series(diffs)
    med = s_diff.rolling(window, center=True, min_periods=3).median().to_numpy()
    raw_mad = (
        pd.Series(np.abs(diffs - med))
        .rolling(window, center=True, min_periods=3)
        .median()
        .to_numpy()
    )
    # Floor MAD to prevent z-score blowup on low-motion steady camera segments
    mad = np.maximum(raw_mad, np.maximum(0.08 * med, 0.15))
    hmed = pd.Series(hdiffs).rolling(window, center=True, min_periods=3).median().to_numpy()

    findings: List[FrameFinding] = []
    dup_indices: List[int] = []
    jump_indices: List[int] = []

    safe_fps = fps if fps > 0 else 25.0
    for i, d in enumerate(diffs):
        f_idx = i + 1
        ts = round(f_idx / safe_fps, 4)

        # Frozen / duplicated frame inside a moving neighborhood
        if d <= dup_diff_eps and med[i] > max(10.0 * dup_diff_eps, 2.0):
            dup_indices.append(f_idx)
            findings.append(
                FrameFinding(
                    frame_index=f_idx,
                    timestamp_sec=ts,
                    method="frame_duplication_check",
                    indicator_score=0.8,
                    reason=(
                        f"Near-identical consecutive frame (mean diff={d:.4f} vs "
                        f"local median={med[i]:.3f})."
                    ),
                    measurements={
                        "pixel_mad": round(float(d), 4),
                        "local_median_mad": round(float(med[i]), 4),
                        "dhash_hamming": int(hdists[i]),
                    },
                    localization_supported=False,
                )
            )

        # Abrupt discontinuity (possible frame drop, splice, or frame insertion/reorder)
        z_score = float((d - med[i]) / (1.4826 * mad[i]))
        corroborated = (hdists[i] >= 2) or (hdiffs[i] > max(1.8 * float(hmed[i]), 0.08))
        if z_score > jump_z_thresh and d > max(1.6 * float(med[i]), 2.5) and corroborated:
            # Editorial hard scene-cut guard: a full scene change (very large pixel + dHash
            # jump) that never returns near the prior scene within the next 10 frames is
            # likely a legitimate editorial cut rather than a short inserted/reordered clip.
            is_hard_editorial_cut = False
            if d > 35.0 and hdists[i] >= 20 and 0 < f_idx < len(small_grays) - 1:
                lookahead = small_grays[f_idx + 1 : min(len(small_grays), f_idx + 12)]
                min_return = min(
                    float(np.abs(fr - small_grays[f_idx - 1]).mean()) for fr in lookahead
                )
                if min_return > 22.0:
                    is_hard_editorial_cut = True

            if not is_hard_editorial_cut:
                jump_indices.append(f_idx)
                score = min(1.0, z_score / (jump_z_thresh * 2.5))
                findings.append(
                    FrameFinding(
                        frame_index=f_idx,
                        timestamp_sec=ts,
                        method="frame_discontinuity_check",
                        indicator_score=score,
                        reason=(
                            f"Abrupt temporal jump (z={z_score:.2f}, pixel diff={d:.2f} vs "
                            f"local median={med[i]:.2f}, dHash dist={int(hdists[i])})."
                        ),
                        measurements={
                            "pixel_mad": round(float(d), 4),
                            "local_median_mad": round(float(med[i]), 4),
                            "z_score": round(z_score, 3),
                            "hist_l1_diff": round(float(hdiffs[i]), 4),
                            "dhash_hamming": int(hdists[i]),
                        },
                        localization_supported=False,
                    )
                )

    if dup_indices or jump_indices:
        status = STATUS_SUSPICIOUS
        indicator = max([f.indicator_score for f in findings], default=0.5)
        summary = (
            f"Detected {len(dup_indices)} duplicated frame(s) and "
            f"{len(jump_indices)} abrupt temporal discontinuity/cut event(s)."
        )
    else:
        status = STATUS_CLEAN
        indicator = 0.0
        summary = "No frame duplication or abrupt temporal discontinuity indicators detected."

    return DetectorResult(
        category="temporal",
        detector_name="frame_manipulation_diff_hist_dhash",
        status=status,
        indicator_score=indicator,
        summary=summary,
        findings=findings,
        metrics={
            "frames_scanned": frame_count,
            "duplicate_frames_count": len(dup_indices),
            "jump_events_count": len(jump_indices),
            "median_frame_diff": round(float(np.median(diffs)), 4),
            "pixel_diff_series": [round(float(x), 3) for x in diffs],
        },
        limitations=limitations,
    )

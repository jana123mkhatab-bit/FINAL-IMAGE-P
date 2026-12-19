"""Classical copy-move detection: within-frame (SIFT/ORB + RANSAC) and cross-frame."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import cv2
import numpy as np

from video_processing import FrameRecord

from .evidence import (
    STATUS_CLEAN,
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    DetectorResult,
    FrameFinding,
)


def detect_copy_move_in_frame(
    bgr: np.ndarray,
    feature_type: str = "sift",
    ratio_thresh: float = 0.72,
    min_spatial_dist: Optional[float] = None,
    min_inliers: int = 8,
    ransac_reproj_thresh: float = 3.5,
    max_features: int = 3000,
) -> Dict[str, object]:
    """Detect within-frame cloned regions using SIFT or ORB + RANSAC."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    eff_min_dist = (
        float(min_spatial_dist)
        if min_spatial_dist is not None
        else max(20.0, 0.06 * float(min(gray.shape[:2])))
    )

    if feature_type.lower() == "orb":
        detector = cv2.ORB_create(nfeatures=max_features)
        norm = cv2.NORM_HAMMING
    else:
        detector = cv2.SIFT_create(nfeatures=max_features)
        norm = cv2.NORM_L2

    keypoints, descriptors = detector.detectAndCompute(gray, None)
    empty = {
        "flagged": False,
        "n_keypoints": 0 if keypoints is None else len(keypoints),
        "n_candidate_matches": 0,
        "n_inliers": 0,
        "mask": None,
        "matches": [],
    }
    if descriptors is None or len(keypoints) < max(20, min_inliers * 2):
        return empty

    matcher = cv2.BFMatcher(norm)
    knn = matcher.knnMatch(descriptors, descriptors, k=3)

    src_pts = []
    dst_pts = []
    seen_pairs = set()
    for nbrs in knn:
        if len(nbrs) < 3:
            continue
        # nbrs[0] is the keypoint matched to itself
        m1, m2 = nbrs[1], nbrs[2]
        if m1.distance < ratio_thresh * m2.distance:
            i_idx, j_idx = int(m1.queryIdx), int(m1.trainIdx)
            p = keypoints[i_idx].pt
            q = keypoints[j_idx].pt
            if float(np.hypot(p[0] - q[0], p[1] - q[1])) >= eff_min_dist:
                # Canonicalize direction (p -> q with p < q) so symmetric self-matches
                # do not compete as opposing translations inside RANSAC.
                if (p[0], p[1]) > (q[0], q[1]):
                    p, q = q, p
                    i_idx, j_idx = j_idx, i_idx
                pair_key = (i_idx, j_idx)
                if pair_key not in seen_pairs:
                    seen_pairs.add(pair_key)
                    src_pts.append(p)
                    dst_pts.append(q)

    empty["n_candidate_matches"] = len(src_pts)
    if len(src_pts) < min_inliers:
        return empty

    src_arr = np.float32(src_pts)
    dst_arr = np.float32(dst_pts)
    M, inliers = cv2.estimateAffinePartial2D(
        src_arr,
        dst_arr,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_reproj_thresh,
    )
    if M is None or inliers is None:
        return empty

    inl_mask = inliers.ravel().astype(bool)
    n_inliers = int(inl_mask.sum())
    empty["n_inliers"] = n_inliers

    if n_inliers >= min_inliers:
        pts = np.vstack([src_arr[inl_mask], dst_arr[inl_mask]]).astype(np.int32)
        region_mask = np.zeros(gray.shape, dtype=np.uint8)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(region_mask, hull, 255)

        # Periodic/repetitive background guard: if matched source keypoints alone
        # cover >65% of the entire frame area, it is likely a global repeating texture
        # (tiles, bricks, grid) rather than a localized cloned region.
        src_hull_area = float(cv2.contourArea(cv2.convexHull(src_arr[inl_mask].astype(np.int32))))
        frame_area = float(gray.shape[0] * gray.shape[1])
        if src_hull_area / max(frame_area, 1.0) > 0.65:
            empty["periodic_texture_suppressed"] = True
            return empty

        match_pairs = list(zip(src_arr[inl_mask].tolist(), dst_arr[inl_mask].tolist()))
        return {
            "flagged": True,
            "n_keypoints": len(keypoints),
            "n_candidate_matches": len(src_pts),
            "n_inliers": n_inliers,
            "mask": region_mask,
            "matches": match_pairs,
        }

    return empty


def detect_repeated_segments(
    video_path: Union[str, Path],
    fps: float = 25.0,
    min_segment_len: int = 8,
    min_gap: int = 12,
    rel_thresh: float = 0.5,
    abs_floor: float = 1.5,
    min_motion: float = 1.0,
    max_frames: int = 900,
) -> List[Dict[str, object]]:
    """Detect repeated frame sequences via 32x32 grayscale thumbnail RMS similarity."""
    cap = cv2.VideoCapture(str(video_path))
    thumbs = []
    while len(thumbs) < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        thumbs.append(small.ravel())
    cap.release()

    n = len(thumbs)
    if n < min_segment_len + min_gap:
        return []

    T = np.asarray(thumbs, dtype=np.float32)
    sq = (T ** 2).sum(axis=1)
    dist_sq = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (T @ T.T), 0.0)
    D = np.sqrt(dist_sq / T.shape[1])

    adj = np.sqrt(((T[1:] - T[:-1]) ** 2).mean(axis=1))
    thr = max(abs_floor, rel_thresh * float(np.median(adj)))

    segments: List[Dict[str, object]] = []
    for off in range(min_gap, n - min_segment_len + 1):
        diag = np.diagonal(D, offset=off) <= thr
        run = 0
        for i, matched in enumerate(list(diag) + [False]):
            if matched:
                run += 1
            else:
                if run >= min_segment_len:
                    start = i - run
                    if float(adj[start : start + run - 1].mean()) >= min_motion:
                        segments.append(
                            {
                                "source_start_frame": int(start),
                                "duplicate_start_frame": int(start + off),
                                "length_frames": int(run),
                                "source_start_sec": round(start / max(fps, 1e-3), 3),
                                "duplicate_start_sec": round((start + off) / max(fps, 1e-3), 3),
                            }
                        )
                run = 0
    return segments


def analyze_copy_move(
    frames: Sequence[FrameRecord],
    video_path: Optional[Union[str, Path]] = None,
    fps: float = 25.0,
    feature_type: str = "sift",
    min_inliers: int = 8,
    min_flagged_frames: int = 2,
) -> DetectorResult:
    """Run within-frame and (optionally) cross-frame copy-move analysis."""
    limitations = [
        "Repetitive natural textures (tiles, windows, foliage) can trigger false positives.",
        "Smooth or heavily compressed regions may yield too few keypoints for matching.",
        "Convex-hull overlays estimate candidate matched regions and are not exact ground-truth masks.",
    ]
    valid_frames = [f for f in frames if f.image is not None]
    if not valid_frames:
        return DetectorResult(
            category="spatial",
            detector_name=f"copy_move_{feature_type.lower()}_ransac",
            status=STATUS_INCONCLUSIVE,
            indicator_score=0.0,
            summary="No decodable frames provided for copy-move analysis.",
            limitations=limitations,
        )

    findings: List[FrameFinding] = []
    max_inliers = 0
    low_kp_frames = 0
    for rec in valid_frames:
        res = detect_copy_move_in_frame(
            rec.image, feature_type=feature_type, min_inliers=min_inliers
        )
        if int(res["n_keypoints"]) < 30:
            low_kp_frames += 1
        n_inl = int(res["n_inliers"])
        max_inliers = max(max_inliers, n_inl)
        if res["flagged"]:
            score = min(1.0, n_inl / max(float(min_inliers * 3), 1.0))
            findings.append(
                FrameFinding(
                    frame_index=rec.frame_index,
                    timestamp_sec=rec.timestamp_sec,
                    method=f"copy_move_{feature_type.lower()}_ransac",
                    indicator_score=score,
                    reason=f"{n_inl} RANSAC-verified geometric keypoint self-matches detected.",
                    measurements={
                        "n_keypoints": res["n_keypoints"],
                        "n_candidate_matches": res["n_candidate_matches"],
                        "n_inliers": n_inl,
                    },
                    localization_supported=True,
                    mask=res["mask"],
                    matches=res["matches"],
                )
            )

    repeated_segments: List[Dict[str, object]] = []
    if video_path is not None:
        repeated_segments = detect_repeated_segments(video_path, fps=fps)
        for seg in repeated_segments:
            findings.append(
                FrameFinding(
                    frame_index=int(seg["duplicate_start_frame"]),
                    timestamp_sec=float(seg["duplicate_start_sec"]),
                    method="copy_move_repeated_segment",
                    indicator_score=0.85,
                    reason=(
                        f"Repeated frame sequence of length {seg['length_frames']} "
                        f"(mirrors frames starting at {seg['source_start_frame']})."
                    ),
                    measurements=seg,
                    localization_supported=False,
                )
            )

    spatial_hits = [f for f in findings if f.method.endswith("_ransac")]
    if len(spatial_hits) >= min_flagged_frames or len(repeated_segments) > 0:
        status = STATUS_SUSPICIOUS
        indicator = max([f.indicator_score for f in findings], default=0.0)
        summary = (
            f"Flagged {len(spatial_hits)} frame(s) with within-frame geometric self-matches "
            f"and {len(repeated_segments)} repeated frame segment(s)."
        )
    elif len(spatial_hits) == 1:
        status = STATUS_INCONCLUSIVE
        indicator = spatial_hits[0].indicator_score * 0.5
        summary = (
            "Only 1 sampled frame had geometric self-matches; insufficient consistency "
            "to flag the video alone."
        )
    elif low_kp_frames / max(len(valid_frames), 1) > 0.7:
        status = STATUS_INCONCLUSIVE
        indicator = 0.0
        summary = (
            f"{low_kp_frames} of {len(valid_frames)} frames had too few keypoints (<30) "
            "due to smooth texture or heavy compression; copy-move result is inconclusive."
        )
    else:
        status = STATUS_CLEAN
        indicator = min(0.3, max_inliers / max(float(min_inliers * 3), 1.0))
        summary = "No consistent within-frame copy-move matches or repeated segments detected."

    return DetectorResult(
        category="spatial",
        detector_name=f"copy_move_{feature_type.lower()}_ransac",
        status=status,
        indicator_score=indicator,
        summary=summary,
        findings=findings,
        metrics={
            "frames_analyzed": len(valid_frames),
            "within_frame_hits": len(spatial_hits),
            "repeated_segments_count": len(repeated_segments),
            "max_inliers": max_inliers,
        },
        limitations=limitations,
    )

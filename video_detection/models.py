"""Consolidated Video Forgery Detection models & preprocessing.

Mirrors the flat layout of forgery_models.py / ai_detector.py:
  - Video validation, metadata, frame extraction, and preprocessing
  - Evidence structures (FrameFinding, DetectorResult)
  - Copy-Move detector (SIFT/ORB + RANSAC + repeated segments)
  - Frame Manipulation detector (pixel diff + HSV histogram + dHash)
  - AI / Face Manipulation detector (EfficientNet-B0 ONNX + OpenCV YuNet)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd
from scipy import fft as sp_fft


# ============================================================================
# Section: Video Validation
# ============================================================================

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@dataclass
class ValidationResult:
    """Outcome of validating a candidate video file."""

    is_valid: bool
    path: str
    error: str = ""
    warnings: List[str] = field(default_factory=list)
    file_size_bytes: int = 0
    extension: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def validate_video(
    video_path: Union[str, Path],
    allowed_extensions: set[str] | None = None,
) -> ValidationResult:
    """Validate that a video file exists, has a supported extension, and is readable."""
    p = Path(video_path)
    ext = p.suffix.lower()
    allowed = allowed_extensions or SUPPORTED_EXTENSIONS

    if not p.exists():
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error=f"File does not exist: {p}",
            extension=ext,
        )

    if not p.is_file():
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error=f"Path is not a regular file: {p}",
            extension=ext,
        )

    size = p.stat().st_size
    if size == 0:
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error="Video file is empty (0 bytes).",
            file_size_bytes=0,
            extension=ext,
        )

    if ext not in allowed:
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error=f"Unsupported video extension '{ext}'. Supported: {sorted(allowed)}.",
            file_size_bytes=size,
            extension=ext,
        )

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error="OpenCV could not open the video file (corrupted or unsupported codec).",
            file_size_bytes=size,
            extension=ext,
        )

    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()

    if not ok or frame is None or frame.size == 0:
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error="Video opened, but the first frame could not be decoded.",
            file_size_bytes=size,
            extension=ext,
        )

    warnings: List[str] = []
    if fps is None or fps <= 0 or fps > 240:
        warnings.append(f"Suspicious or missing FPS header ({fps}); fallback FPS may be used.")
    if frame_count is None or frame_count <= 0:
        warnings.append("Frame count header missing or zero; frames will be counted sequentially.")

    return ValidationResult(
        is_valid=True,
        path=str(p),
        warnings=warnings,
        file_size_bytes=size,
        extension=ext,
    )


# ============================================================================
# Section: Video Metadata Extraction
# ============================================================================

@dataclass
class VideoMetadata:
    """Technical metadata recorded for an analyzed video."""

    path: str
    filename: str
    extension: str
    file_size_bytes: int
    file_size_mb: float
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    codec: str
    bitrate_kbps: float
    fps_estimated: bool = False
    frame_count_recounted: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _decode_fourcc(fourcc_int: int) -> str:
    if not fourcc_int or fourcc_int <= 0:
        return "unknown"
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    text = "".join(c if 32 <= ord(c) < 127 else "" for c in chars).strip()
    return text or "unknown"


def extract_metadata(
    video_path: Union[str, Path],
    fallback_fps: float = 25.0,
) -> VideoMetadata:
    """Extract duration, FPS, frame dimensions, codec, and bitrate from a video."""
    p = Path(video_path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {p}")

    size_bytes = p.stat().st_size
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Unable to open video for metadata extraction: {p}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)

    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        cap.release()
        raise ValueError(f"Unable to read first frame from video: {p}")

    if width <= 0 or height <= 0:
        height, width = first_frame.shape[:2]

    fps_estimated = False
    if math.isnan(fps) or fps <= 0.0 or fps > 240.0:
        fps = fallback_fps
        fps_estimated = True

    frame_count_recounted = False
    if frame_count <= 0:
        frame_count = 1
        while cap.grab():
            frame_count += 1
        frame_count_recounted = True

    cap.release()

    duration_sec = round(frame_count / fps, 4) if fps > 0 else 0.0
    size_mb = round(size_bytes / 1_000_000.0, 4)
    bitrate_kbps = round((size_bytes * 8.0 / 1000.0) / max(duration_sec, 1e-6), 2)

    return VideoMetadata(
        path=str(p),
        filename=p.name,
        extension=p.suffix.lower(),
        file_size_bytes=size_bytes,
        file_size_mb=size_mb,
        width=width,
        height=height,
        fps=round(fps, 4),
        frame_count=frame_count,
        duration_sec=duration_sec,
        codec=_decode_fourcc(fourcc),
        bitrate_kbps=bitrate_kbps,
        fps_estimated=fps_estimated,
        frame_count_recounted=frame_count_recounted,
    )


# ============================================================================
# Section: Frame Extraction
# ============================================================================

@dataclass
class ExtractionConfig:
    """Configuration controlling how frames are sampled from a video."""

    sample_every_sec: float = 0.5
    max_frames: int = 120
    frame_step: Optional[int] = None
    start_sec: float = 0.0
    end_sec: Optional[float] = None
    save_dir: Optional[Union[str, Path]] = None
    image_format: str = "png"  # PNG avoids adding extra lossy JPEG artifacts


@dataclass
class FrameRecord:
    """Extracted frame paired with its original index and timestamp."""

    frame_index: int
    timestamp_sec: float
    image: Optional[np.ndarray] = None
    saved_path: Optional[str] = None


def compute_sample_indices(
    frame_count: int,
    fps: float,
    config: ExtractionConfig,
) -> List[int]:
    """Compute sorted frame indices to extract according to config."""
    if frame_count <= 0:
        return []

    safe_fps = fps if fps > 0 else 25.0
    start_idx = max(0, int(round(config.start_sec * safe_fps)))
    end_idx = (
        min(frame_count - 1, int(round(config.end_sec * safe_fps)))
        if config.end_sec is not None
        else frame_count - 1
    )
    if start_idx > end_idx:
        return []

    if config.frame_step is not None and config.frame_step > 0:
        step = int(config.frame_step)
    else:
        step = max(1, int(round(safe_fps * max(config.sample_every_sec, 1e-3))))

    indices = list(range(start_idx, end_idx + 1, step))
    if config.max_frames and len(indices) > config.max_frames:
        lin = np.linspace(0, len(indices) - 1, config.max_frames)
        indices = [indices[int(round(pos))] for pos in lin]

    return sorted(set(indices))


def extract_frames(
    video_path: Union[str, Path],
    config: Optional[ExtractionConfig] = None,
    target_indices: Optional[Iterable[int]] = None,
    metadata: Optional[VideoMetadata] = None,
    keep_in_memory: bool = True,
) -> List[FrameRecord]:
    """Extract frames sequentially via grab/retrieve to keep timestamps accurate."""
    cfg = config or ExtractionConfig()
    meta = metadata or extract_metadata(video_path)

    if target_indices is not None:
        wanted = sorted(
            {int(i) for i in target_indices if 0 <= int(i) < meta.frame_count}
        )
    else:
        wanted = compute_sample_indices(meta.frame_count, meta.fps, cfg)

    if not wanted:
        return []

    wanted_set = set(wanted)
    last_wanted = wanted[-1]

    out_dir: Optional[Path] = None
    if cfg.save_dir is not None:
        out_dir = Path(cfg.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video for frame extraction: {video_path}")

    records: List[FrameRecord] = []
    idx = 0
    while idx <= last_wanted:
        if not cap.grab():
            break
        if idx in wanted_set:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                ts = round(idx / meta.fps, 4)
                saved_path: Optional[str] = None
                if out_dir is not None:
                    fp = out_dir / f"frame_{idx:06d}.{cfg.image_format}"
                    cv2.imwrite(str(fp), frame)
                    saved_path = str(fp)
                records.append(
                    FrameRecord(
                        frame_index=idx,
                        timestamp_sec=ts,
                        image=frame if keep_in_memory else None,
                        saved_path=saved_path,
                    )
                )
        idx += 1

    cap.release()
    return records


def extract_around_indices(
    video_path: Union[str, Path],
    center_indices: Sequence[int],
    radius: int = 3,
    metadata: Optional[VideoMetadata] = None,
    save_dir: Optional[Union[str, Path]] = None,
) -> List[FrameRecord]:
    """Perform targeted extraction around suspicious frame indices."""
    meta = metadata or extract_metadata(video_path)
    targets = set()
    for center in center_indices:
        for offset in range(-radius, radius + 1):
            idx = int(center) + offset
            if 0 <= idx < meta.frame_count:
                targets.add(idx)

    cfg = ExtractionConfig(save_dir=save_dir)
    return extract_frames(video_path, config=cfg, target_indices=sorted(targets), metadata=meta)


# ============================================================================
# Section: Frame Preprocessing
# ============================================================================

def resize_preserve_aspect(
    image: np.ndarray,
    max_dim: Optional[int] = None,
    target_size: Optional[Tuple[int, int]] = None,
    letterbox: bool = False,
) -> np.ndarray:
    """Resize a frame while preserving aspect ratio.

    Leave max_dim and target_size as None when full-resolution forensic
    signals (e.g., noise residuals or fine compression cues) must be preserved.
    """
    h, w = image.shape[:2]
    if target_size is not None:
        tw, th = target_size
        if not letterbox:
            interp = cv2.INTER_AREA if (tw < w or th < h) else cv2.INTER_LINEAR
            return cv2.resize(image, (tw, th), interpolation=interp)
        scale = min(tw / w, th / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (nw, nh), interpolation=interp)
        channels = image.shape[2] if image.ndim == 3 else 1
        canvas = (
            np.zeros((th, tw, channels), dtype=image.dtype)
            if image.ndim == 3
            else np.zeros((th, tw), dtype=image.dtype)
        )
        y0, x0 = (th - nh) // 2, (tw - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        return canvas

    if max_dim is None or max(h, w) <= max_dim:
        return image.copy()

    scale = max_dim / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)


def to_grayscale(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def to_rgb(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_ycrcb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)


def to_hsv(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)


def compute_color_histogram(
    bgr: np.ndarray,
    bins: int = 32,
    color_space: str = "hsv",
) -> np.ndarray:
    """Compute a normalized concatenated per-channel color histogram."""
    if color_space == "hsv":
        img = to_hsv(bgr)
        ranges = [(0, 180), (0, 256), (0, 256)]
    elif color_space == "ycrcb":
        img = to_ycrcb(bgr)
        ranges = [(0, 256), (0, 256), (0, 256)]
    else:
        img = bgr
        ranges = [(0, 256), (0, 256), (0, 256)]

    hists = []
    for ch, rng in enumerate(ranges):
        h = cv2.calcHist([img], [ch], None, [bins], list(rng)).ravel().astype(np.float32)
        total = float(h.sum())
        if total > 0:
            h /= total
        hists.append(h)
    return np.concatenate(hists)


# ============================================================================
# Section: Forensic Evidence Structures
# ============================================================================

STATUS_CLEAN = "No manipulation indicators detected"
STATUS_SUSPICIOUS = "Potentially manipulated"
STATUS_INCONCLUSIVE = "Inconclusive"


@dataclass
class FrameFinding:
    """Single frame-level forensic indicator."""

    frame_index: int
    timestamp_sec: float
    method: str
    indicator_score: float  # Uncalibrated measurement/indicator, NOT a probability
    reason: str
    measurements: Dict[str, Any] = field(default_factory=dict)
    bbox: Optional[Tuple[int, int, int, int]] = None
    localization_supported: bool = False
    # Kept out of JSON serialization; used by evidence_visualization
    heatmap: Optional[np.ndarray] = field(default=None, repr=False)
    mask: Optional[np.ndarray] = field(default=None, repr=False)
    matches: Optional[List[Tuple[List[float], List[float]]]] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "timestamp_sec": float(self.timestamp_sec),
            "method": self.method,
            "indicator_score": round(float(self.indicator_score), 4),
            "reason": self.reason,
            "measurements": self.measurements,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "localization_supported": self.localization_supported,
        }


@dataclass
class DetectorResult:
    """Aggregated output of a single detector module on one video."""

    category: str  # "spatial", "temporal", or "ai_face"
    detector_name: str
    status: str  # STATUS_CLEAN | STATUS_SUSPICIOUS | STATUS_INCONCLUSIVE
    indicator_score: float
    summary: str
    findings: List[FrameFinding] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "detector_name": self.detector_name,
            "status": self.status,
            "indicator_score": round(float(self.indicator_score), 4),
            "summary": self.summary,
            "findings": [f.to_dict() for f in self.findings],
            "metrics": self.metrics,
            "limitations": self.limitations,
        }


# ============================================================================
# Section: Spatial Copy-Move Detector
# ============================================================================




def detect_copy_move_in_frame(
    bgr: np.ndarray,
    feature_type: str = "sift",
    ratio_thresh: float = 0.72,
    min_spatial_dist: Optional[float] = None,
    min_inliers: int = 8,
    ransac_reproj_thresh: float = 3.5,
    max_features: int = 3000,
    min_patch_ncc: float = 0.80,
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

        # Pixel-level patch verification: warp the source region onto the target hull
        # via the RANSAC transform M and verify high normalized cross-correlation (NCC).
        # Natural repeating textures (blinds, tiles, foliage) align sparse keypoints but
        # fail pixel-level similarity across the interior of the hull.
        dst_hull = cv2.convexHull(dst_arr[inl_mask].astype(np.int32))
        dst_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillConvexPoly(dst_mask, dst_hull, 1)
        if int(dst_mask.sum()) >= 25:
            warped = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]))
            a = warped[dst_mask > 0].astype(np.float32)
            b = gray[dst_mask > 0].astype(np.float32)
            if float(a.std()) > 1.0 and float(b.std()) > 1.0:
                ncc = float(np.corrcoef(a, b)[0, 1])
                empty["patch_ncc"] = round(ncc, 4)
                if ncc < min_patch_ncc:
                    empty["low_patch_correlation_suppressed"] = True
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


# ============================================================================
# Section: Temporal Frame Manipulation Detector
# ============================================================================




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


# ============================================================================
# Section: AI / Face Manipulation Detector (EfficientNet-B0 ONNX + YuNet)
# ============================================================================



DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "face_manipulation_config.json"
)
LOCAL_HAAR_CASCADE_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "haarcascade_frontalface_default.xml"
)
LOCAL_YUNET_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
)
DEFAULT_ONNX_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "face_forgery_efficientnet_b0.onnx"
)
_ONNX_NET_CACHE: Dict[str, Any] = {}

DOCUMENTED_LIMITATIONS = [
    "Trained on multi-compression FaceForensics++ c23 + c40 (450 train / 108 val / 144 test videos across Deepfakes, Face2Face, FaceSwap, NeuralTextures) with domain augmentations, but has not been validated on external datasets (e.g., Celeb-DF v2, DFDC) or unseen generative video models.",
    "Outputs are forensic indicators—not absolute proof of authenticity or forgery.",
    "Face localization uses OpenCV YuNet (with Haar cascade fallback), which improves pose/lighting robustness but can still miss heavily occluded or very tiny faces.",
    "Extreme video recompression or very low resolution can degrade detection confidence.",
]


def _load_onnx_net(onnx_path: Path) -> Optional[Any]:
    """Load and cache the EfficientNet-B0 ONNX model via OpenCV DNN."""
    key = str(onnx_path.resolve())
    if key in _ONNX_NET_CACHE:
        return _ONNX_NET_CACHE[key]
    if not onnx_path.exists() or not hasattr(cv2, "dnn"):
        return None
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    _ONNX_NET_CACHE[key] = net
    return net


def _predict_crop_fake_prob(
    bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    net: Any,
    onnx_cfg: Dict[str, Any],
) -> Optional[float]:
    """Crop face with margin, apply ImageNet RGB normalization, and return sigmoid fake probability."""
    x, y, fw, fh = bbox
    h, w = bgr.shape[:2]
    margin_ratio = float(onnx_cfg.get("face_margin_ratio", 0.25))
    in_size = int(onnx_cfg.get("input_size", 224))
    mean = np.asarray(onnx_cfg.get("rgb_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.asarray(onnx_cfg.get("rgb_std", [0.229, 0.224, 0.225]), dtype=np.float32)

    m = int(margin_ratio * max(fw, fh))
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(w, x + fw + m), min(h, y + fh + m)
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    rgb = cv2.cvtColor(cv2.resize(crop, (in_size, in_size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    arr = (rgb.astype(np.float32) / 255.0 - mean) / std
    blob = np.transpose(arr, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    net.setInput(blob)
    logit_bias = float(onnx_cfg.get("logit_prior_bias", 0.0))
    logit = float(net.forward().ravel()[0]) + logit_bias
    return float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))


def load_face_manipulation_config(
    config_path: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], Path]:
    """Load frozen thresholds and model parameters from JSON."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Face manipulation config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    return cfg, path


def _detect_face_bbox(
    gray: np.ndarray,
    haar_cascade: Optional[Any],
    bgr: Optional[np.ndarray] = None,
    yunet: Optional[Any] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Detect primary face bbox using OpenCV YuNet (pose/lighting robust) with Haar fallback."""
    h, w = gray.shape[:2]
    if yunet is not None and bgr is not None and bgr.ndim == 3:
        scale = 0.5 if max(h, w) > 640 else 1.0
        img = (
            cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else bgr
        )
        ih, iw = img.shape[:2]
        yunet.setInputSize((iw, ih))
        _, faces = yunet.detect(img)
        if faces is not None and len(faces) > 0:
            best = max(faces, key=lambda f: float(f[2]) * float(f[3]) * float(f[-1]))
            x, y, fw, fh = [int(round(v / scale)) for v in best[:4]]
            x, y = max(0, x), max(0, y)
            fw, fh = min(w - x, fw), min(h - y, fh)
            if fw >= 24 and fh >= 24:
                return (x, y, fw, fh)

    if haar_cascade is not None:
        scale = 0.5 if max(h, w) > 640 else 1.0
        det_gray = (
            cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else gray
        )
        min_side = max(32, int(min(h, w) * scale) // 10)
        faces = haar_cascade.detectMultiScale(
            det_gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side)
        )
        if len(faces) == 0:
            return None
        fx, fy, fw, fh = max(faces, key=lambda f: int(f[2]) * int(f[3]))
        x, y = max(0, int(fx / scale)), max(0, int(fy / scale))
        fw, fh = min(w - x, int(fw / scale)), min(h - y, int(fh / scale))
        return (x, y, fw, fh) if fw >= 24 and fh >= 24 else None

    return None


def _compute_log_fft_high_ratio(
    face_gray: np.ndarray,
    roi_size: int = 128,
    radial_cutoff: float = 0.5,
) -> float:
    """Compute 2D FFT log-magnitude high-frequency energy ratio inside the face ROI."""
    g = cv2.resize(face_gray, (roi_size, roi_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    win = np.outer(np.hanning(roi_size), np.hanning(roi_size)).astype(np.float32)
    log_mag = np.log1p(np.abs(sp_fft.fftshift(sp_fft.fft2(g * win))))
    cy = cx = roi_size // 2
    yy, xx = np.ogrid[:roi_size, :roi_size]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (np.hypot(cy, cx) + 1e-6)
    return float(log_mag[r >= radial_cutoff].sum() / (log_mag.sum() + 1e-8))


def _compute_spatial_face_cues(
    gray: np.ndarray,
    bbox: Tuple[int, int, int, int],
    roi_size: int = 128,
    radial_cutoff: float = 0.5,
) -> Optional[Dict[str, float]]:
    """Compute within-frame self-referenced spatial, noise, spectral, and lower/upper face cues."""
    x, y, fw, fh = bbox
    h, w = gray.shape[:2]
    face_gray = gray[y : y + fh, x : x + fw]
    margin = max(8, int(0.20 * max(fw, fh)))
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(w, x + fw + margin), min(h, y + fh + margin)
    outer_gray = gray[y0:y1, x0:x1]

    ring_mask = np.ones(outer_gray.shape, dtype=bool)
    ring_mask[y - y0 : y - y0 + fh, x - x0 : x - x0 + fw] = False

    cx0, cx1 = int(0.20 * fw), max(int(0.80 * fw), int(0.20 * fw) + 1)
    cy0, cy1 = int(0.20 * fh), max(int(0.80 * fh), int(0.20 * fh) + 1)
    inner_gray = face_gray[cy0:cy1, cx0:cx1]

    if not np.any(ring_mask) or inner_gray.size == 0:
        return None

    # 1. Inner-face vs outer-ring Laplacian sharpness ratio
    in_lap = float(cv2.Laplacian(inner_gray, cv2.CV_64F).var())
    rg_lap = float(cv2.Laplacian(outer_gray, cv2.CV_64F)[ring_mask].var())
    lap_ratio = float((in_lap + 1e-4) / (rg_lap + 1e-4))

    # 2. Inner-face vs outer-ring median noise-residual log-ratio
    res_in = inner_gray.astype(np.float32) - cv2.medianBlur(inner_gray, 3).astype(np.float32)
    res_out = outer_gray.astype(np.float32) - cv2.medianBlur(outer_gray, 3).astype(np.float32)
    noise_log_ratio = float(np.log((float(res_in.std()) + 1e-4) / (float(res_out[ring_mask].std()) + 1e-4)))

    # 3. Self-referenced face vs outer-ring high-frequency FFT difference
    fft_in = _compute_log_fft_high_ratio(face_gray, roi_size=roi_size, radial_cutoff=radial_cutoff)
    fft_out = _compute_log_fft_high_ratio(outer_gray, roi_size=roi_size, radial_cutoff=radial_cutoff)
    fft_ring_diff = float(fft_in - fft_out)

    # 4. Lower-face (mouth/chin) vs upper-face (forehead/eyes) sharpness log-ratio
    mid_y = max(1, fh // 2)
    up_g = face_gray[:mid_y, cx0:cx1]
    lo_g = face_gray[mid_y:, cx0:cx1]
    up_lap = float(cv2.Laplacian(up_g, cv2.CV_64F).var()) if up_g.size else 1e-4
    lo_lap = float(cv2.Laplacian(lo_g, cv2.CV_64F).var()) if lo_g.size else 1e-4
    lu_lap_log = float(np.log((lo_lap + 1e-4) / (up_lap + 1e-4)))

    return {
        "lap_var_ratio": lap_ratio,
        "noise_log_ratio": noise_log_ratio,
        "log_fft_high_ratio": fft_in,
        "fft_ring_diff": fft_ring_diff,
        "lu_lap_log": lu_lap_log,
    }


def _score_from_features(
    features: Dict[str, Optional[float]],
    cfg: Dict[str, Any],
) -> Optional[float]:
    """Apply frozen DEV authentic-reference two-branch classical scoring."""
    score, _, _ = _score_and_agreement_from_features(features, cfg)
    return score


def _score_and_agreement_from_features(
    features: Dict[str, Optional[float]],
    cfg: Dict[str, Any],
) -> Tuple[Optional[float], int, str]:
    """Return (clipped_two_branch_score, agreeing_cues_count, active_branch).

    Evaluates two complementary classical branches calibrated on authentic DEV videos:
      1. smoothing_suppression: detects neural smoothing / high-frequency suppression
         (e.g., autoencoder Deepfakes, NeuralTextures).
      2. sharpening_reenactment: detects over-sharpened 3D warps and lower-face
         expression reenactment (e.g., FaceSwap, Face2Face).
    """
    norm = cfg["robust_normalization_dev"]
    reg = cfg.get("regularization", {})
    z_clip = float(reg.get("z_score_clip", 2.5))
    required = [
        "lap_var_ratio_mean",
        "noise_log_ratio_mean",
        "log_fft_high_ratio_mean",
        "log_fft_high_ratio_std",
        "fft_ring_diff_mean",
        "lu_lap_log_mean",
    ]
    if any(features.get(k) is None or np.isnan(float(features[k])) for k in required):
        return None, 0, "none"

    def _z(key: str, sign: float) -> float:
        val = sign * (float(features[key]) - norm[key]["median"]) / norm[key]["iqr"]
        return float(np.clip(val, -z_clip, z_clip)) if z_clip > 0 else float(val)

    branches = cfg.get("two_branch_weights", {})
    w_smooth = branches.get(
        "smoothing_suppression",
        {
            "log_fft_high_ratio_mean": 0.40,
            "noise_log_ratio_mean": 0.25,
            "lap_var_ratio_mean": 0.25,
            "log_fft_high_ratio_std": 0.10,
        },
    )
    w_sharp = branches.get(
        "sharpening_reenactment",
        {
            "fft_ring_diff_mean": 0.35,
            "lu_lap_log_mean": 0.30,
            "lap_var_ratio_mean": 0.20,
            "log_fft_high_ratio_mean": 0.15,
        },
    )

    b1_cues = [
        _z("log_fft_high_ratio_mean", -1.0),
        _z("noise_log_ratio_mean", -1.0),
        _z("lap_var_ratio_mean", -1.0),
        _z("log_fft_high_ratio_std", -1.0),
    ]
    b1_score = (
        w_smooth["log_fft_high_ratio_mean"] * b1_cues[0]
        + w_smooth["noise_log_ratio_mean"] * b1_cues[1]
        + w_smooth["lap_var_ratio_mean"] * b1_cues[2]
        + w_smooth["log_fft_high_ratio_std"] * b1_cues[3]
    )
    b1_agree = sum(c > 0.0 for c in b1_cues[:3])

    b2_cues = [
        _z("fft_ring_diff_mean", +1.0),
        _z("lu_lap_log_mean", +1.0),
        _z("lap_var_ratio_mean", +1.0),
        _z("log_fft_high_ratio_mean", +1.0),
    ]
    b2_score = (
        w_sharp["fft_ring_diff_mean"] * b2_cues[0]
        + w_sharp["lu_lap_log_mean"] * b2_cues[1]
        + w_sharp["lap_var_ratio_mean"] * b2_cues[2]
        + w_sharp["log_fft_high_ratio_mean"] * b2_cues[3]
    )
    b2_agree = sum(c > 0.0 for c in b2_cues[:3])

    if b1_score >= b2_score:
        return round(float(b1_score), 5), int(b1_agree), "smoothing_suppression"
    return round(float(b2_score), 5), int(b2_agree), "sharpening_reenactment"


def _init_face_detector() -> Tuple[Optional[Any], Optional[Any], str]:
    yunet = None
    haar = None
    backend = "none"
    if LOCAL_YUNET_PATH.exists() and hasattr(cv2, "FaceDetectorYN_create"):
        yunet = cv2.FaceDetectorYN_create(
            str(LOCAL_YUNET_PATH), "", (320, 320), score_threshold=0.6, nms_threshold=0.3, top_k=5
        )
        backend = "opencv_yunet"
    if hasattr(cv2, "CascadeClassifier"):
        candidates: List[Path] = []
        if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            candidates.append(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        if LOCAL_HAAR_CASCADE_PATH.exists():
            candidates.append(LOCAL_HAAR_CASCADE_PATH)
        for cand in candidates:
            if cand.exists():
                c = cv2.CascadeClassifier(str(cand))
                if not c.empty():
                    haar = c
                    if backend == "none":
                        backend = "opencv_haar_cascade"
                    break
    return haar, yunet, backend


def detect_ai_face_manipulation(
    video_path: Union[str, Path],
    config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run calibrated classical face-manipulation analysis on a video file.

    Returns a JSON-serializable dictionary with overall verdict, uncalibrated
    composite score, individual handcrafted measurements, suspicious frame
    timestamps/bounding boxes, method name, and documented limitations.
    """
    cfg, cfg_path = load_face_manipulation_config(config_path)
    method_name = str(cfg.get("method", "classical_handcrafted_face_manipulation_rules"))
    thresholds = cfg["decision_thresholds"]
    ext_cfg = cfg["feature_extraction"]
    n_lap = int(ext_cfg.get("n_evenly_spaced_frames_laplacian", 15))
    n_pairs = int(ext_cfg.get("n_adjacent_pairs_fft_and_flow", 10))
    roi_size = int(ext_cfg.get("face_roi_size", 128))
    radial_cutoff = float(ext_cfg.get("fft_high_freq_radial_cutoff", 0.5))
    min_valid_pairs = int(ext_cfg.get("min_valid_face_pairs", 3))

    def _inconclusive_response(reason: str, error: str = "", backend: str = "none", features: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "verdict": STATUS_INCONCLUSIVE,
            "method": method_name,
            "uncalibrated_composite_score": None,
            "score_note": cfg.get(
                "note",
                "Composite score is an uncalibrated classical forensic indicator, not a probability or proof of forgery.",
            ),
            "reason": reason,
            "features": features or {
                "lap_var_ratio_mean": None,
                "log_fft_high_ratio_mean": None,
                "log_fft_high_ratio_std": None,
                "face_flow_jitter_std": None,
                "valid_face_pairs": 0,
                "laplacian_face_frames": 0,
                "detector_backend": backend,
            },
            "thresholds": {
                "low_threshold": thresholds["low_threshold"],
                "center_threshold": thresholds["center_threshold"],
                "high_threshold": thresholds["high_threshold"],
            },
            "suspicious_frames": [],
            "limitations": list(DOCUMENTED_LIMITATIONS),
            "config_path": str(cfg_path),
            "error": error,
        }

    p = Path(video_path)
    if not p.exists() or not p.is_file():
        return _inconclusive_response(
            reason=f"Video file not found: {p}",
            error=f"FileNotFoundError: {p}",
        )
    if p.stat().st_size == 0:
        return _inconclusive_response(
            reason="Video file is empty (0 bytes).",
            error="EmptyFileError",
        )

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        return _inconclusive_response(
            reason="Could not open video file (corrupted or unsupported codec).",
            error="VideoOpenError",
        )

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if np.isnan(fps) or fps <= 0.0 or fps > 240.0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        # Count sequentially if container header omits frame count
        cnt = 0
        while cap.grab():
            cnt += 1
        total_frames = cnt
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    if total_frames < 3:
        cap.release()
        return _inconclusive_response(
            reason=f"Video has too few decodable frames ({total_frames}) for classical face-manipulation analysis.",
            error="InsufficientFrames",
        )

    haar, yunet, backend = _init_face_detector()
    lap_indices = set(np.linspace(0, max(total_frames - 1, 0), n_lap).astype(int).tolist())
    pair_starts = sorted(set(np.linspace(0, max(total_frames - 2, 0), n_pairs).astype(int).tolist()))
    pair_set = set(pair_starts)
    all_targets = sorted(lap_indices | pair_set)

    lap_ratios: List[float] = []
    noise_log_ratios: List[float] = []
    fft_vals: List[float] = []
    fft_ring_diffs: List[float] = []
    lu_lap_logs: List[float] = []
    flow_mags: List[float] = []
    per_frame_evidence: List[Dict[str, Any]] = []

    norm = cfg["robust_normalization_dev"]
    onnx_cfg = cfg.get("onnx_model", {})
    onnx_file = cfg_path.parent / str(onnx_cfg.get("filename", DEFAULT_ONNX_MODEL_PATH.name))
    onnx_net = _load_onnx_net(onnx_file) if cfg.get("deep_learning_used", False) else None
    max_crops = int(onnx_cfg.get("max_crops", 8))
    crop_probs: List[float] = []

    needed_indices = set(all_targets) | {i + 1 for i in pair_set}
    max_needed = max(needed_indices) if needed_indices else 0
    decoded_bgr: Dict[int, np.ndarray] = {}
    decoded_gray: Dict[int, np.ndarray] = {}
    for cur_idx in range(max_needed + 1):
        if not cap.grab():
            break
        if cur_idx in needed_indices:
            ok_ret, frame_bgr = cap.retrieve()
            if ok_ret and frame_bgr is not None:
                decoded_bgr[cur_idx] = frame_bgr
                decoded_gray[cur_idx] = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    cap.release()

    for idx in all_targets:
        g1 = decoded_gray.get(int(idx))
        if g1 is None:
            continue
        bbox = _detect_face_bbox(g1, haar, bgr=decoded_bgr.get(int(idx)), yunet=yunet)
        if bbox is None:
            continue

        x, y, fw, fh = bbox
        face_g1 = g1[y : y + fh, x : x + fw]
        if face_g1.size == 0:
            continue

        cues = _compute_spatial_face_cues(g1, bbox, roi_size=roi_size, radial_cutoff=radial_cutoff)
        if cues is None:
            continue

        frame_lap = cues["lap_var_ratio"]
        frame_fft = cues["log_fft_high_ratio"]
        lap_ratios.append(frame_lap)
        noise_log_ratios.append(cues["noise_log_ratio"])
        fft_vals.append(frame_fft)
        fft_ring_diffs.append(cues["fft_ring_diff"])
        lu_lap_logs.append(cues["lu_lap_log"])

        crop_prob: Optional[float] = None
        if onnx_net is not None and len(crop_probs) < max_crops and int(idx) in decoded_bgr:
            crop_prob = _predict_crop_fake_prob(decoded_bgr[int(idx)], bbox, onnx_net, onnx_cfg)
            if crop_prob is not None:
                crop_probs.append(crop_prob)

        if idx in pair_set:
            g2 = decoded_gray.get(int(idx) + 1)
            if g2 is not None:
                face_g2 = g2[y : y + fh, x : x + fw]
                if face_g2.size > 0:
                    r1 = cv2.resize(face_g1, (roi_size, roi_size), interpolation=cv2.INTER_AREA)
                    r2 = cv2.resize(face_g2, (roi_size, roi_size), interpolation=cv2.INTER_AREA)
                    flow = cv2.calcOpticalFlowFarneback(
                        r1, r2, None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                    flow_mags.append(float(mag.mean()))

        if crop_prob is not None:
            frame_score = crop_prob
            reasons = [f"efficientnet_b0 fake_prob={crop_prob:.3f}", f"lap_ratio={frame_lap:.3f}"]
        else:
            z_lap = (frame_lap - norm["lap_var_ratio_mean"]["median"]) / norm["lap_var_ratio_mean"]["iqr"]
            z_fft = (frame_fft - norm["log_fft_high_ratio_mean"]["median"]) / norm["log_fft_high_ratio_mean"]["iqr"]
            z_frd = (cues["fft_ring_diff"] - norm["fft_ring_diff_mean"]["median"]) / norm["fft_ring_diff_mean"]["iqr"]
            z_lu = (cues["lu_lap_log"] - norm["lu_lap_log_mean"]["median"]) / norm["lu_lap_log_mean"]["iqr"]
            frame_score = max(
                0.5 * (-z_lap) + 0.5 * (-z_fft),
                0.4 * z_frd + 0.35 * z_lu + 0.25 * z_lap,
            )
            reasons = [
                f"lap_ratio={frame_lap:.3f}",
                f"fft_ring_diff={cues['fft_ring_diff']:.4f}",
                f"lu_lap_log={cues['lu_lap_log']:.3f}",
            ]

        per_frame_evidence.append(
            {
                "frame_index": int(idx),
                "timestamp_sec": round(float(idx) / fps, 4),
                "bbox": [int(x), int(y), int(fw), int(fh)],
                "lap_var_ratio": round(frame_lap, 5) if frame_lap is not None else None,
                "log_fft_high_ratio": round(frame_fft, 5) if frame_fft is not None else None,
                "frame_indicator_score": round(float(frame_score), 5),
                "reason": "; ".join(reasons) if reasons else "face ROI analyzed",
            }
        )

    features: Dict[str, Any] = {
        "lap_var_ratio_mean": round(float(np.mean(lap_ratios)), 5) if lap_ratios else None,
        "noise_log_ratio_mean": round(float(np.mean(noise_log_ratios)), 5) if noise_log_ratios else None,
        "log_fft_high_ratio_mean": round(float(np.mean(fft_vals)), 5) if fft_vals else None,
        "log_fft_high_ratio_std": round(float(np.std(fft_vals)), 5) if len(fft_vals) >= 2 else None,
        "fft_ring_diff_mean": round(float(np.mean(fft_ring_diffs)), 5) if fft_ring_diffs else None,
        "lu_lap_log_mean": round(float(np.mean(lu_lap_logs)), 5) if lu_lap_logs else None,
        "face_flow_jitter_std": round(float(np.std(np.diff(flow_mags))), 5) if len(flow_mags) >= 2 else None,
        "valid_face_pairs": len(flow_mags),
        "laplacian_face_frames": len(lap_ratios),
        "detector_backend": backend,
    }

    if len(flow_mags) < min_valid_pairs or len(lap_ratios) < min_valid_pairs:
        return _inconclusive_response(
            reason=(
                f"Only {len(flow_mags)} valid face pairs and {len(lap_ratios)} Laplacian face frames "
                f"detected (minimum {min_valid_pairs} required); verdict is Inconclusive."
            ),
            backend=backend,
            features=features,
        )

    low_thr = float(thresholds["low_threshold"])
    high_thr = float(thresholds["high_threshold"])

    if onnx_net is not None and len(crop_probs) >= int(onnx_cfg.get("min_valid_crops", 3)):
        score = round(float(np.mean(crop_probs)), 5)
        features["efficientnet_mean_prob"] = score
        features["efficientnet_crops_scored"] = len(crop_probs)
        features["active_branch"] = "efficientnet_b0_onnx"
        if score >= high_thr:
            verdict = STATUS_SUSPICIOUS
            reason = (
                f"EfficientNet-B0 mean face manipulation probability ({score:.4f}) >= "
                f"high_threshold ({high_thr:.4f}) across {len(crop_probs)} face crops."
            )
        elif score < low_thr:
            verdict = STATUS_CLEAN
            reason = (
                f"EfficientNet-B0 mean face manipulation probability ({score:.4f}) < "
                f"low_threshold ({low_thr:.4f}) across {len(crop_probs)} face crops."
            )
        else:
            verdict = STATUS_INCONCLUSIVE
            reason = (
                f"EfficientNet-B0 mean probability ({score:.4f}) falls inside the Inconclusive band "
                f"[{low_thr:.4f}, {high_thr:.4f})."
            )
    else:
        score, agreeing_cues, active_branch = _score_and_agreement_from_features(features, cfg)
        if score is None:
            return _inconclusive_response(
                reason="Could not compute all configured face features.",
                backend=backend,
                features=features,
            )

        min_agreeing = int(cfg.get("regularization", {}).get("min_agreeing_cues", 2))
        features["agreeing_cues"] = agreeing_cues
        features["active_branch"] = active_branch

        if score >= high_thr and agreeing_cues >= min_agreeing:
            verdict = STATUS_SUSPICIOUS
            reason = (
                f"Uncalibrated composite indicator ({score:.4f}) >= high_threshold ({high_thr:.4f}) "
                f"via {active_branch} branch with {agreeing_cues} agreeing cues."
            )
        elif score >= high_thr and agreeing_cues < min_agreeing:
            verdict = STATUS_INCONCLUSIVE
            reason = (
                f"Composite indicator ({score:.4f}) exceeded high_threshold ({high_thr:.4f}) but only "
                f"{agreeing_cues}/{min_agreeing} cues agreed; downgraded to Inconclusive to prevent single-feature false positives."
            )
        elif score < low_thr:
            verdict = STATUS_CLEAN
            reason = (
                f"Uncalibrated composite indicator ({score:.4f}) < low_threshold ({low_thr:.4f}); "
                "no consistent classical face-manipulation indicators detected."
            )
        else:
            verdict = STATUS_INCONCLUSIVE
            reason = (
                f"Uncalibrated composite indicator ({score:.4f}) falls inside the Inconclusive band "
                f"[{low_thr:.4f}, {high_thr:.4f})."
            )

    # Surface top suspicious frames for evidence visualization when suspicious or inconclusive
    suspicious_frames = sorted(
        [e for e in per_frame_evidence if e["frame_indicator_score"] > 0],
        key=lambda e: e["frame_indicator_score"],
        reverse=True,
    )[:6] if verdict != STATUS_CLEAN else []

    return {
        "verdict": verdict,
        "method": method_name,
        "uncalibrated_composite_score": score,
        "score_note": cfg.get(
            "note",
            "Composite score is an uncalibrated classical forensic indicator, not a probability or proof of forgery.",
        ),
        "reason": reason,
        "features": features,
        "thresholds": {
            "low_threshold": low_thr,
            "center_threshold": float(thresholds["center_threshold"]),
            "high_threshold": high_thr,
        },
        "suspicious_frames": suspicious_frames,
        "limitations": list(DOCUMENTED_LIMITATIONS),
        "config_path": str(cfg_path),
        "error": "",
    }


def analyze_ai_face_manipulation(
    frames: Sequence[FrameRecord],
    video_path: Optional[Union[str, Path]] = None,
    config_path: Optional[Union[str, Path]] = None,
    min_face_frames: Optional[int] = None,
) -> DetectorResult:
    """Pipeline-compatible wrapper returning a DetectorResult.

    When video_path is supplied, runs the full calibrated adjacent-pair detector
    (detect_ai_face_manipulation). When only pre-extracted FrameRecords are passed,
    evaluates the same frozen config features on those frames.
    """
    if video_path is not None:
        res = detect_ai_face_manipulation(video_path, config_path=config_path)
        findings = [
            FrameFinding(
                frame_index=int(sf["frame_index"]),
                timestamp_sec=float(sf["timestamp_sec"]),
                method=res["method"],
                indicator_score=float(sf["frame_indicator_score"]),
                reason=str(sf["reason"]),
                measurements={
                    "lap_var_ratio": sf["lap_var_ratio"],
                    "log_fft_high_ratio": sf["log_fft_high_ratio"],
                },
                bbox=tuple(sf["bbox"]) if sf.get("bbox") else None,
                localization_supported=True,
            )
            for sf in res["suspicious_frames"]
        ]
        raw_score = res["uncalibrated_composite_score"]
        return DetectorResult(
            category="ai_face",
            detector_name=res["method"],
            status=res["verdict"],
            indicator_score=float(raw_score) if raw_score is not None else 0.0,
            summary=res["reason"],
            findings=findings,
            metrics={**res["features"], "thresholds": res["thresholds"]},
            limitations=res["limitations"],
        )

    # Frame-sequence fallback (for unit tests passing in-memory FrameRecords)
    cfg, _ = load_face_manipulation_config(config_path)
    method_name = str(cfg.get("method", "classical_handcrafted_face_manipulation_rules"))
    ext_cfg = cfg["feature_extraction"]
    roi_size = int(ext_cfg.get("face_roi_size", 128))
    radial_cutoff = float(ext_cfg.get("fft_high_freq_radial_cutoff", 0.5))
    min_req = min_face_frames if min_face_frames is not None else int(ext_cfg.get("min_valid_face_pairs", 3))

    valid = [f for f in frames if f.image is not None]
    if not valid:
        return DetectorResult(
            category="ai_face",
            detector_name=method_name,
            status=STATUS_INCONCLUSIVE,
            indicator_score=0.0,
            summary="No decodable frames provided for AI/face manipulation analysis.",
            limitations=list(DOCUMENTED_LIMITATIONS),
        )

    haar, yunet, backend = _init_face_detector()
    lap_ratios: List[float] = []
    noise_log_ratios: List[float] = []
    fft_vals: List[float] = []
    fft_ring_diffs: List[float] = []
    lu_lap_logs: List[float] = []
    flow_mags: List[float] = []
    prev_roi: Optional[np.ndarray] = None
    findings: List[FrameFinding] = []

    for rec in valid:
        gray = cv2.cvtColor(rec.image, cv2.COLOR_BGR2GRAY) if rec.image.ndim == 3 else rec.image
        bbox = _detect_face_bbox(gray, haar, bgr=rec.image if rec.image.ndim == 3 else None, yunet=yunet)
        if bbox is None:
            prev_roi = None
            continue
        x, y, fw, fh = bbox
        face_g = gray[y : y + fh, x : x + fw]
        if face_g.size == 0:
            continue

        cues = _compute_spatial_face_cues(gray, bbox, roi_size=roi_size, radial_cutoff=radial_cutoff)
        if cues is None:
            continue
        lr = cues["lap_var_ratio"]
        fft_r = cues["log_fft_high_ratio"]
        lap_ratios.append(lr)
        noise_log_ratios.append(cues["noise_log_ratio"])
        fft_vals.append(fft_r)
        fft_ring_diffs.append(cues["fft_ring_diff"])
        lu_lap_logs.append(cues["lu_lap_log"])

        cur_roi = cv2.resize(face_g, (roi_size, roi_size), interpolation=cv2.INTER_AREA)
        if prev_roi is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_roi, cur_roi, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            flow_mags.append(float(mag.mean()))
        prev_roi = cur_roi

        findings.append(
            FrameFinding(
                frame_index=rec.frame_index,
                timestamp_sec=rec.timestamp_sec,
                method=method_name,
                indicator_score=0.0,
                reason=f"lap_var_ratio={lr:.3f}, fft_ring_diff={cues['fft_ring_diff']:.4f}",
                measurements={"lap_var_ratio": lr, "log_fft_high_ratio": fft_r},
                bbox=bbox,
                localization_supported=True,
            )
        )

    if len(lap_ratios) < min_req or len(fft_vals) < min_req:
        return DetectorResult(
            category="ai_face",
            detector_name=method_name,
            status=STATUS_INCONCLUSIVE,
            indicator_score=0.0,
            summary=(
                f"Detected a face in only {len(lap_ratios)} of {len(valid)} sampled frames "
                f"(minimum {min_req} required); result is inconclusive."
            ),
            metrics={
                "frames_analyzed": len(valid),
                "frames_with_face": len(lap_ratios),
                "detector_backend": backend,
            },
            limitations=list(DOCUMENTED_LIMITATIONS),
        )

    features = {
        "lap_var_ratio_mean": float(np.mean(lap_ratios)),
        "noise_log_ratio_mean": float(np.mean(noise_log_ratios)),
        "log_fft_high_ratio_mean": float(np.mean(fft_vals)),
        "log_fft_high_ratio_std": float(np.std(fft_vals)) if len(fft_vals) >= 2 else 0.0,
        "fft_ring_diff_mean": float(np.mean(fft_ring_diffs)),
        "lu_lap_log_mean": float(np.mean(lu_lap_logs)),
        "face_flow_jitter_std": float(np.std(np.diff(flow_mags))) if len(flow_mags) >= 2 else 0.0,
    }
    score_val, agreeing_cues, active_branch = _score_and_agreement_from_features(features, cfg)
    score = score_val if score_val is not None else 0.0
    features["agreeing_cues"] = agreeing_cues
    features["active_branch"] = active_branch
    low_thr = float(cfg["decision_thresholds"]["low_threshold"])
    high_thr = float(cfg["decision_thresholds"]["high_threshold"])

    if score >= high_thr:
        status = STATUS_SUSPICIOUS
        summary = f"Uncalibrated composite indicator ({score:.4f}) >= high_threshold ({high_thr:.4f})."
    elif score < low_thr:
        status = STATUS_CLEAN
        summary = f"Uncalibrated composite indicator ({score:.4f}) < low_threshold ({low_thr:.4f})."
        findings = []
    else:
        status = STATUS_INCONCLUSIVE
        summary = f"Uncalibrated composite indicator ({score:.4f}) inside Inconclusive band [{low_thr:.4f}, {high_thr:.4f})."

    return DetectorResult(
        category="ai_face",
        detector_name=method_name,
        status=status,
        indicator_score=score,
        summary=summary,
        findings=findings[:6],
        metrics={
            **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in features.items()},
            "detector_backend": backend,
        },
        limitations=list(DOCUMENTED_LIMITATIONS),
    )


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "ValidationResult",
    "validate_video",
    "VideoMetadata",
    "extract_metadata",
    "ExtractionConfig",
    "FrameRecord",
    "compute_sample_indices",
    "extract_frames",
    "extract_around_indices",
    "resize_preserve_aspect",
    "to_grayscale",
    "to_rgb",
    "to_ycrcb",
    "to_hsv",
    "to_lab",
    "compute_color_histogram",
    "STATUS_CLEAN",
    "STATUS_SUSPICIOUS",
    "STATUS_INCONCLUSIVE",
    "FrameFinding",
    "DetectorResult",
    "detect_copy_move_in_frame",
    "detect_repeated_segments",
    "analyze_copy_move",
    "compute_dhash",
    "analyze_frame_manipulation",
    "load_face_manipulation_config",
    "detect_ai_face_manipulation",
    "analyze_ai_face_manipulation",
]

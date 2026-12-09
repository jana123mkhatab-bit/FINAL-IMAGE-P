"""Calibrated classical AI / face manipulation detector (strictly no deep learning).

Uses ONLY opencv-python (cv2), numpy, scipy, and Python standard library.
Automatically loads frozen DEV-calibrated normalization, weights, and Inconclusive-band
thresholds from models/face_manipulation_config.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy import fft as sp_fft

from analysis import ClassicalFaceAnalyzer
from video_processing import FrameRecord

from .evidence import (
    STATUS_CLEAN,
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    DetectorResult,
    FrameFinding,
)

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "face_manipulation_config.json"
)
LOCAL_HAAR_CASCADE_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "haarcascade_frontalface_default.xml"
)

DOCUMENTED_LIMITATIONS = [
    "Uses handcrafted classical computer-vision features only (zero deep learning); high-quality modern deepfakes may evade detection.",
    "Thresholds were calibrated on a small FaceForensics++ c23 Deepfakes dev split (n=72) and have not been validated across all manipulation generators or independent datasets (e.g., Celeb-DF v2, DFDC).",
    "Composite scores are uncalibrated forensic indicators—not calibrated probabilities or absolute proof of manipulation.",
    "Classical face localization (OpenCV Haar cascade on OpenCV 4.x; luminance-symmetry fallback on OpenCV 5.x) degrades on profile poses, occlusions, and extreme lighting.",
    "Heavy video recompression, low resolution, or shallow depth of field can suppress high-frequency FFT and Laplacian sharpness cues.",
]


def load_face_manipulation_config(
    config_path: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], Path]:
    """Load frozen classical thresholds and normalization parameters from JSON."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Face manipulation config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if cfg.get("deep_learning_used", False):
        raise ValueError("Configuration violates no-deep-learning requirement.")
    return cfg, path


def _detect_face_bbox(
    gray: np.ndarray,
    bgr: np.ndarray,
    haar_cascade: Optional[Any],
    fallback_analyzer: ClassicalFaceAnalyzer,
) -> Optional[Tuple[int, int, int, int]]:
    """Detect primary frontal face bbox using OpenCV Haar cascade (or classical fallback on OpenCV 5.x)."""
    h, w = gray.shape[:2]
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

    return fallback_analyzer.detect_primary_face(bgr)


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


def _compute_lap_var_ratio(
    gray: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Optional[float]:
    """Compute inner-face vs outer-boundary-ring Laplacian variance ratio."""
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
    in_lap = float(cv2.Laplacian(inner_gray, cv2.CV_64F).var())
    rg_lap = float(cv2.Laplacian(outer_gray, cv2.CV_64F)[ring_mask].var())
    return float((in_lap + 1e-4) / (rg_lap + 1e-4))


def _score_from_features(
    features: Dict[str, Optional[float]],
    cfg: Dict[str, Any],
) -> Optional[float]:
    """Apply frozen DEV median/IQR robust normalization and classical weights."""
    norm = cfg["robust_normalization_dev"]
    weights = cfg["feature_weights"]
    required = [
        "lap_var_ratio_mean",
        "log_fft_high_ratio_mean",
        "log_fft_high_ratio_std",
        "face_flow_jitter_std",
    ]
    if any(features.get(k) is None or np.isnan(float(features[k])) for k in required):
        return None

    z_lap = (norm["lap_var_ratio_mean"]["median"] - float(features["lap_var_ratio_mean"])) / norm["lap_var_ratio_mean"]["iqr"]
    z_fft = (norm["log_fft_high_ratio_mean"]["median"] - float(features["log_fft_high_ratio_mean"])) / norm["log_fft_high_ratio_mean"]["iqr"]
    z_fft_std = (norm["log_fft_high_ratio_std"]["median"] - float(features["log_fft_high_ratio_std"])) / norm["log_fft_high_ratio_std"]["iqr"]
    z_flow = (float(features["face_flow_jitter_std"]) - norm["face_flow_jitter_std"]["median"]) / norm["face_flow_jitter_std"]["iqr"]

    score = (
        weights["lap_var_ratio_mean"] * z_lap
        + weights["log_fft_high_ratio_mean"] * z_fft
        + weights["log_fft_high_ratio_std"] * z_fft_std
        + weights["face_flow_jitter_std"] * z_flow
    )
    return round(float(score), 5)


def _init_face_detector() -> Tuple[Optional[Any], ClassicalFaceAnalyzer, str]:
    fallback = ClassicalFaceAnalyzer()
    haar = None
    backend = fallback.backend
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
                    backend = "opencv_haar_cascade"
                    break
    return haar, fallback, backend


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

    haar, fallback, backend = _init_face_detector()
    lap_indices = set(np.linspace(0, max(total_frames - 1, 0), n_lap).astype(int).tolist())
    pair_starts = sorted(set(np.linspace(0, max(total_frames - 2, 0), n_pairs).astype(int).tolist()))
    pair_set = set(pair_starts)
    all_targets = sorted(lap_indices | pair_set)

    lap_ratios: List[float] = []
    fft_vals: List[float] = []
    flow_mags: List[float] = []
    per_frame_evidence: List[Dict[str, Any]] = []

    norm = cfg["robust_normalization_dev"]
    w = cfg["feature_weights"]

    for idx in all_targets:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok1, f1 = cap.read()
        if not ok1 or f1 is None:
            continue
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
        bbox = _detect_face_bbox(g1, f1, haar, fallback)
        if bbox is None:
            continue

        x, y, fw, fh = bbox
        face_g1 = g1[y : y + fh, x : x + fw]
        if face_g1.size == 0:
            continue

        frame_lap: Optional[float] = None
        frame_fft: Optional[float] = None

        if idx in lap_indices:
            lr = _compute_lap_var_ratio(g1, bbox)
            if lr is not None:
                lap_ratios.append(lr)
                frame_lap = lr

        if idx in pair_set:
            ok2, f2 = cap.read()
            if ok2 and f2 is not None:
                g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
                face_g2 = g2[y : y + fh, x : x + fw]
                if face_g2.size > 0:
                    fft_r = _compute_log_fft_high_ratio(face_g1, roi_size=roi_size, radial_cutoff=radial_cutoff)
                    fft_vals.append(fft_r)
                    frame_fft = fft_r

                    r1 = cv2.resize(face_g1, (roi_size, roi_size), interpolation=cv2.INTER_AREA)
                    r2 = cv2.resize(face_g2, (roi_size, roi_size), interpolation=cv2.INTER_AREA)
                    flow = cv2.calcOpticalFlowFarneback(
                        r1, r2, None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                    flow_mags.append(float(mag.mean()))

        # Per-frame suspiciousness score (for evidence frame ranking & bbox visualization)
        frame_score = 0.0
        reasons = []
        if frame_lap is not None:
            zl = (norm["lap_var_ratio_mean"]["median"] - frame_lap) / norm["lap_var_ratio_mean"]["iqr"]
            frame_score += w["lap_var_ratio_mean"] * zl
            if frame_lap < norm["lap_var_ratio_mean"]["median"]:
                reasons.append(f"inner/outer Laplacian ratio={frame_lap:.3f}")
        if frame_fft is not None:
            zf = (norm["log_fft_high_ratio_mean"]["median"] - frame_fft) / norm["log_fft_high_ratio_mean"]["iqr"]
            frame_score += w["log_fft_high_ratio_mean"] * zf
            if frame_fft < norm["log_fft_high_ratio_mean"]["median"]:
                reasons.append(f"face log-FFT high-freq ratio={frame_fft:.4f}")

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

    cap.release()

    features: Dict[str, Any] = {
        "lap_var_ratio_mean": round(float(np.mean(lap_ratios)), 5) if lap_ratios else None,
        "log_fft_high_ratio_mean": round(float(np.mean(fft_vals)), 5) if fft_vals else None,
        "log_fft_high_ratio_std": round(float(np.std(fft_vals)), 5) if len(fft_vals) >= 2 else None,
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

    score = _score_from_features(features, cfg)
    if score is None:
        return _inconclusive_response(
            reason="Could not compute all configured classical face features.",
            backend=backend,
            features=features,
        )

    low_thr = float(thresholds["low_threshold"])
    high_thr = float(thresholds["high_threshold"])

    if score >= high_thr:
        verdict = STATUS_SUSPICIOUS
        reason = (
            f"Uncalibrated composite indicator ({score:.4f}) >= high_threshold ({high_thr:.4f}); "
            "face ROI exhibits classical blur/high-frequency suppression indicators."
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

    haar, fallback, backend = _init_face_detector()
    lap_ratios: List[float] = []
    fft_vals: List[float] = []
    flow_mags: List[float] = []
    prev_roi: Optional[np.ndarray] = None
    findings: List[FrameFinding] = []

    for rec in valid:
        gray = cv2.cvtColor(rec.image, cv2.COLOR_BGR2GRAY) if rec.image.ndim == 3 else rec.image
        bbox = _detect_face_bbox(gray, rec.image, haar, fallback)
        if bbox is None:
            prev_roi = None
            continue
        x, y, fw, fh = bbox
        face_g = gray[y : y + fh, x : x + fw]
        if face_g.size == 0:
            continue

        lr = _compute_lap_var_ratio(gray, bbox)
        if lr is not None:
            lap_ratios.append(lr)
        fft_r = _compute_log_fft_high_ratio(face_g, roi_size=roi_size, radial_cutoff=radial_cutoff)
        fft_vals.append(fft_r)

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
                reason=f"lap_var_ratio={lr:.3f}, log_fft_high_ratio={fft_r:.4f}" if lr is not None else "face analyzed",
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
        "log_fft_high_ratio_mean": float(np.mean(fft_vals)),
        "log_fft_high_ratio_std": float(np.std(fft_vals)) if len(fft_vals) >= 2 else 0.0,
        "face_flow_jitter_std": float(np.std(np.diff(flow_mags))) if len(flow_mags) >= 2 else 0.0,
    }
    score = _score_from_features(features, cfg) or 0.0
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
        metrics={**{k: round(v, 5) for k, v in features.items()}, "detector_backend": backend},
        limitations=list(DOCUMENTED_LIMITATIONS),
    )

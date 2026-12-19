"""Calibrated AI / face manipulation detector (EfficientNet-B0 ONNX via OpenCV DNN + classical fallback).

Loads models/face_forgery_efficientnet_b0.onnx using cv2.dnn.readNetFromONNX() (no local
PyTorch or TensorFlow installation required) alongside frozen VAL-calibrated thresholds
from models/face_manipulation_config.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy import fft as sp_fft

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


def _compute_lap_var_ratio(
    gray: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Optional[float]:
    """Compute inner-face vs outer-boundary-ring Laplacian variance ratio."""
    cues = _compute_spatial_face_cues(gray, bbox)
    return cues["lap_var_ratio"] if cues is not None else None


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
        metrics={**{k: round(v, 5) for k, v in features.items()}, "detector_backend": backend},
        limitations=list(DOCUMENTED_LIMITATIONS),
    )

"""Leakage-safe dataset splitting, technical-property checks, and evaluation runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from detection import STATUS_SUSPICIOUS
from reporting import VideoForensicsPipeline
from video_processing import extract_metadata, validate_video

from .metrics import evaluate_by_group


def split_by_source_video(
    df: pd.DataFrame,
    source_col: str = "source_video_id",
    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> pd.DataFrame:
    """Assign train/val/test splits grouped by source video to prevent data leakage."""
    if source_col not in df.columns:
        raise ValueError(f"Missing required source-video column '{source_col}'.")

    rng = np.random.RandomState(seed)
    sources = list(df[source_col].unique())
    rng.shuffle(sources)

    n = len(sources)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    train_set = set(sources[:n_train])
    val_set = set(sources[n_train : n_train + n_val])

    def _assign(src: Any) -> str:
        if src in train_set:
            return "train"
        if src in val_set:
            return "val"
        return "test"

    out = df.copy()
    out["split"] = out[source_col].map(_assign)
    return out


def assert_no_source_leakage(
    df: pd.DataFrame,
    source_col: str = "source_video_id",
    split_col: str = "split",
) -> None:
    """Raise AssertionError if any source video appears in more than one split."""
    counts = df.groupby(source_col)[split_col].nunique()
    leaked = counts[counts > 1]
    if len(leaked) > 0:
        raise AssertionError(
            f"Data leakage detected: {len(leaked)} source video(s) span multiple splits: "
            f"{leaked.index.tolist()[:5]}"
        )


def check_technical_properties(df: pd.DataFrame, path_col: str = "path") -> pd.DataFrame:
    """Inspect resolution, FPS, codec, duration, and bitrate across classes to catch shortcuts."""
    rows = []
    for rec in df.itertuples():
        p = getattr(rec, path_col)
        val = validate_video(p)
        if not val.is_valid:
            rows.append({"path": p, "valid": False, "error": val.error})
            continue
        meta = extract_metadata(p)
        rows.append(
            {
                "path": p,
                "valid": True,
                "width": meta.width,
                "height": meta.height,
                "fps": meta.fps,
                "duration_sec": meta.duration_sec,
                "codec": meta.codec,
                "bitrate_kbps": meta.bitrate_kbps,
            }
        )
    props = pd.DataFrame(rows)
    return df.reset_index(drop=True).merge(props.drop(columns=["path"]), left_index=True, right_index=True)


def run_evaluation(
    manifest_df: pd.DataFrame,
    pipeline: Optional[VideoForensicsPipeline] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the classical pipeline on a manifest and return per-video and per-category summaries.

    Expected columns: path, label (0=authentic, 1=manipulated), dataset,
    manipulation_category, is_synthetic (bool).
    """
    pipe = pipeline or VideoForensicsPipeline()
    records = []
    for row in manifest_df.itertuples():
        rep = pipe.analyze(row.path)
        verdict = rep["decision"]["overall_classification"]
        det_scores = [d["indicator_score"] for d in rep.get("detectors", [])]
        max_score = max(det_scores) if det_scores else 0.0
        records.append(
            {
                "path": row.path,
                "label": int(row.label),
                "dataset": getattr(row, "dataset", "unknown"),
                "manipulation_category": getattr(row, "manipulation_category", "unknown"),
                "is_synthetic": bool(getattr(row, "is_synthetic", False)),
                "prediction_label": verdict,
                "pred_binary": int(verdict == STATUS_SUSPICIOUS),
                "indicator_score": round(float(max_score), 4),
                "runtime_sec": rep.get("runtime_sec", 0.0),
            }
        )
    per_video = pd.DataFrame(records)
    summary = evaluate_by_group(per_video)
    return per_video, summary


def audit_metadata_shortcut(
    df: pd.DataFrame,
    feature_cols: Tuple[str, ...] = ("width", "height", "fps", "duration_sec", "bitrate_kbps"),
    group_col: str = "source_video_id",
    seed: int = 42,
) -> Dict[str, Any]:
    """Test whether file metadata alone predicts the label (dataset/encoding shortcut bias).

    An AUC near 0.50 indicates no metadata shortcut; AUC >> 0.65 warns that class
    labels are confounded with resolution, FPS, duration, or bitrate.
    """
    cols = [c for c in feature_cols if c in df.columns]
    valid = df.dropna(subset=cols + ["label"])
    if len(valid) < 10 or valid["label"].nunique() < 2 or not cols:
        return {"shortcut_auc": None, "warning": "Insufficient data to run metadata shortcut audit."}

    groups = valid[group_col] if group_col in valid.columns else pd.Series(range(len(valid)))
    n_splits = min(5, int(groups.nunique()))
    if n_splits < 2:
        return {"shortcut_auc": None, "warning": "Fewer than 2 distinct source groups."}

    clf = RandomForestClassifier(n_estimators=50, max_depth=4, random_state=seed)
    probs = cross_val_predict(
        clf, valid[cols], valid["label"].astype(int), cv=GroupKFold(n_splits=n_splits), groups=groups, method="predict_proba"
    )[:, 1]
    auc = round(float(roc_auc_score(valid["label"].astype(int), probs)), 4)
    warn = (
        "HIGH SHORTCUT RISK: metadata alone predicts labels well above chance; balance resolution/bitrate/codec across classes."
        if auc >= 0.65
        else "OK: no strong metadata shortcut detected."
    )
    return {"shortcut_auc": auc, "warning": warn}


def _transform_video(
    src: Union[str, Path],
    dst: Union[str, Path],
    frame_fn: Callable[[np.ndarray], np.ndarray],
) -> None:
    cap = cv2.VideoCapture(str(src))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        vw.write(frame_fn(frame))
    cap.release()
    vw.release()


def run_robustness_audit(
    manifest_df: pd.DataFrame,
    work_dir: Union[str, Path],
    pipeline: Optional[VideoForensicsPipeline] = None,
) -> pd.DataFrame:
    """Apply label-preserving perturbations equally to all classes to measure bias/drift."""
    pipe = pipeline or VideoForensicsPipeline()
    out_root = Path(work_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    transforms: Dict[str, Optional[Callable[[np.ndarray], np.ndarray]]] = {
        "original": None,
        "brightness_plus30": lambda im: np.clip(im.astype(np.int16) + 30, 0, 255).astype(np.uint8),
        "brightness_minus30": lambda im: np.clip(im.astype(np.int16) - 30, 0, 255).astype(np.uint8),
        "downscale_0.5x": lambda im: cv2.resize(
            cv2.resize(im, (max(16, im.shape[1] // 2), max(16, im.shape[0] // 2)), interpolation=cv2.INTER_AREA),
            (im.shape[1], im.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        ),
    }

    rows = []
    for t_name, fn in transforms.items():
        t_df = manifest_df.copy()
        if fn is not None:
            t_dir = out_root / t_name
            t_dir.mkdir(parents=True, exist_ok=True)
            new_paths = []
            for idx, r in enumerate(t_df.itertuples()):
                dst = t_dir / f"vid_{idx}.mp4"
                _transform_video(r.path, dst, fn)
                new_paths.append(str(dst))
            t_df["path"] = new_paths

        _, summary = run_evaluation(t_df, pipeline=pipe)
        summary["perturbation"] = t_name
        rows.append(summary)

    return pd.concat(rows, ignore_index=True)

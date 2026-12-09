"""Evaluation metrics and validation-only threshold selection."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_scores: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Compute precision, recall, F1, FPR, specificity, and confusion matrix."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()

    out: Dict[str, Any] = {
        "n_samples": int(len(yt)),
        "accuracy": round(float(accuracy_score(yt, yp)), 4) if len(yt) else 0.0,
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "f1_score": round(float(f1_score(yt, yp, zero_division=0)), 4),
        "fpr": round(float(fp / max(tn + fp, 1)), 4),
        "specificity": round(float(tn / max(tn + fp, 1)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    if y_scores is not None and len(set(yt.tolist())) > 1:
        ys = np.asarray(y_scores, dtype=float)
        out["roc_auc"] = round(float(roc_auc_score(yt, ys)), 4)
        out["pr_auc"] = round(float(average_precision_score(yt, ys)), 4)
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None

    return out


def tune_threshold_on_validation(
    y_val: Sequence[int],
    scores_val: Sequence[float],
    min_precision: float = 0.80,
) -> Tuple[float, str]:
    """Choose a decision threshold strictly on validation data, to freeze before testing."""
    yt = np.asarray(y_val, dtype=int)
    ys = np.asarray(scores_val, dtype=float)
    prec, rec, thr = precision_recall_curve(yt, ys)
    prec, rec = prec[:-1], rec[:-1]
    if len(thr) == 0:
        return 0.5, "default fallback (empty threshold curve)"

    feasible = prec >= min_precision
    if np.any(feasible):
        idx = np.where(feasible)[0][int(np.argmax(rec[feasible]))]
        return float(thr[idx]), f"max recall with precision >= {min_precision:.2f}"

    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-9)
    best_idx = int(np.argmax(f1))
    return float(thr[best_idx]), "fallback: best validation F1 (precision target unreachable)"


def evaluate_by_group(
    df: pd.DataFrame,
    group_cols: Sequence[str] = ("dataset", "manipulation_category", "is_synthetic"),
) -> pd.DataFrame:
    """Report evaluation metrics separately per dataset, manipulation type, and synthetic flag."""
    cols = [c for c in group_cols if c in df.columns]
    rows = []
    grouped = df.groupby(cols, dropna=False) if cols else [(("all",), df)]
    for key, sub in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(cols, key)) if cols else {"group": "all"}
        inc_rate = (
            float((sub["prediction_label"] == "Inconclusive").mean())
            if "prediction_label" in sub.columns and len(sub)
            else 0.0
        )
        m = compute_classification_metrics(
            sub["label"].values,
            sub["pred_binary"].values,
            sub["indicator_score"].values if "indicator_score" in sub.columns else None,
        )
        row.update(
            {
                "n_samples": m["n_samples"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "fpr": m["fpr"],
                "inconclusive_rate": round(inc_rate, 4),
                "tn": m["confusion_matrix"]["tn"],
                "fp": m["confusion_matrix"]["fp"],
                "fn": m["confusion_matrix"]["fn"],
                "tp": m["confusion_matrix"]["tp"],
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)

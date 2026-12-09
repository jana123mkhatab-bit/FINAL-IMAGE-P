"""Zero-disk cross-manipulation evaluation on unseen FaceForensics++ Face2Face c23 videos.

Streams 30 original + 30 Face2Face c23 videos from completely unseen source IDs
(file_pairs[25:40], strictly disjoint from file_pairs[:25] used in dev/test),
scores each immediately with detection.ai_face_manipulation.detect_ai_face_manipulation()
using the exact frozen models/face_manipulation_config.json (zero retuning),
and deletes every .mp4 immediately after scoring so 0 MB remain on disk.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import urllib.request
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detection import (
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    detect_ai_face_manipulation,
    load_face_manipulation_config,
)
from evaluation import compute_classification_metrics

EU2_BASE = "https://kaldir.vc.in.tum.de/faceforensics/v3/"


def fetch_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_temp_mp4(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dst.open("wb") as fh:
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            fh.write(chunk)


def main() -> None:
    t0 = time.perf_counter()
    cfg, cfg_path = load_face_manipulation_config()
    center_thr = float(cfg["decision_thresholds"]["center_threshold"])

    # Fetch official FF++ pair list and select pairs [25:40] (strictly disjoint from [:25])
    file_pairs = fetch_json(EU2_BASE + "misc/filelist.json")
    prior_ids = {tok for pair in file_pairs[:25] for tok in pair}
    unseen_pairs = file_pairs[25:40]  # 15 pairs -> 30 original + 30 Face2Face
    unseen_ids = {tok for pair in unseen_pairs for tok in pair}
    assert len(prior_ids & unseen_ids) == 0, "Identity overlap with prior [:25] split!"

    orig_stems = [tok for pair in unseen_pairs for tok in pair]  # 30 originals
    f2f_stems = []
    for a, b in unseen_pairs:
        f2f_stems.append(f"{a}_{b}")
        f2f_stems.append(f"{b}_{a}")  # 30 Face2Face

    plan = [
        ("original", 0, s, f"{EU2_BASE}original_sequences/youtube/c23/videos/{s}.mp4")
        for s in orig_stems
    ] + [
        ("Face2Face", 1, s, f"{EU2_BASE}manipulated_sequences/Face2Face/c23/videos/{s}.mp4")
        for s in f2f_stems
    ]

    print(
        f"Streaming {len(plan)} unseen videos (30 original + 30 Face2Face) from EU2 "
        f"using frozen {cfg_path.name}...",
        flush=True,
    )

    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, (cls_name, label, stem, url) in enumerate(plan, 1):
            vp = tmp_root / f"{cls_name}_{stem}.mp4"
            try:
                download_temp_mp4(url, vp)
                res = detect_ai_face_manipulation(vp)
            finally:
                vp.unlink(missing_ok=True)

            feats = res["features"]
            rows.append(
                {
                    "video_id": f"{cls_name}_{stem}",
                    "class_name": cls_name,
                    "label": label,
                    "verdict": res["verdict"],
                    "score": res["uncalibrated_composite_score"],
                    "valid_face_pairs": feats.get("valid_face_pairs", 0),
                    "detector_backend": feats.get("detector_backend", "unknown"),
                    "lap_var_ratio_mean": feats.get("lap_var_ratio_mean"),
                    "log_fft_high_ratio_mean": feats.get("log_fft_high_ratio_mean"),
                    "log_fft_high_ratio_std": feats.get("log_fft_high_ratio_std"),
                    "face_flow_jitter_std": feats.get("face_flow_jitter_std"),
                    "reason": res["reason"],
                    "error": res["error"],
                }
            )
            if idx % 10 == 0 or idx == len(plan):
                print(
                    f"  Progress: {idx}/{len(plan)} scored ({time.perf_counter() - t0:.1f}s elapsed)",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    valid_scores = df.dropna(subset=["score"])
    inc_mask = df["verdict"] == STATUS_INCONCLUSIVE
    inc_pct = round(float(inc_mask.mean() * 100.0), 2)

    # 1) Metrics on DECIDED predictions (excluding Inconclusive band)
    dec_df = df[~inc_mask]
    m_decided = compute_classification_metrics(
        dec_df["label"].values,
        (dec_df["verdict"] == STATUS_SUSPICIOUS).astype(int).values,
        dec_df["score"].values if len(dec_df) else None,
    )

    # 2) Metrics on ALL scored videos at frozen center_threshold (no abstention)
    m_all_center = compute_classification_metrics(
        valid_scores["label"].values,
        (valid_scores["score"].values >= center_thr).astype(int),
        valid_scores["score"].values,
    )

    # 3-way breakdown by class
    ct3 = pd.crosstab(df["class_name"], df["verdict"]).to_dict(orient="index")

    # Failure cases (FP, FN, or Inconclusive)
    failures = [
        {
            "video_id": r["video_id"],
            "class_name": r["class_name"],
            "verdict": r["verdict"],
            "score": r["score"],
            "valid_face_pairs": r["valid_face_pairs"],
            "lap_var_ratio_mean": r["lap_var_ratio_mean"],
            "log_fft_high_ratio_mean": r["log_fft_high_ratio_mean"],
        }
        for r in rows
        if (r["label"] == 1 and r["verdict"] != STATUS_SUSPICIOUS)
        or (r["label"] == 0 and r["verdict"] == STATUS_SUSPICIOUS)
        or r["verdict"] == STATUS_INCONCLUSIVE
    ]

    report = {
        "evaluation_regime": "Cross-manipulation unseen-identity test: FaceForensics++ c23 original (30) vs Face2Face (30) from file_pairs[25:40]",
        "config_used": str(cfg_path),
        "deep_learning_used": False,
        "retuning_performed": False,
        "disk_footprint_after_run_mb": 0.0,
        "n_videos": int(len(df)),
        "identity_overlap_with_dev": 0,
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "inconclusive_pct": inc_pct,
        "roc_auc_all_scored": m_all_center["roc_auc"],
        "pr_auc_all_scored": m_all_center["pr_auc"],
        "three_way_confusion": ct3,
        "decided_metrics": m_decided,
        "all_videos_center_threshold_metrics": m_all_center,
        "mean_features_by_class": df.groupby("class_name")[
            ["lap_var_ratio_mean", "log_fft_high_ratio_mean", "log_fft_high_ratio_std", "face_flow_jitter_std", "valid_face_pairs"]
        ].mean().round(5).to_dict(orient="index"),
        "failure_and_inconclusive_count": len(failures),
        "sample_failure_cases": failures[:15],
    }

    out_path = ROOT / "reports" / "cross_manipulation_evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved full report to: {out_path}")
    print("\n=== CROSS-MANIPULATION SUMMARY (30 unseen original vs 30 unseen Face2Face c23) ===")
    print(f"ROC-AUC (all scored): {report['roc_auc_all_scored']} | Inconclusive %: {inc_pct}% ({int(inc_mask.sum())}/{len(df)})")
    print("\n3-Way Confusion Table:")
    print(pd.crosstab(df["class_name"], df["verdict"]).to_string())
    print("\nDecided Metrics (excluding Inconclusive):", json.dumps(m_decided, indent=2))
    print("\nAll-60 Metrics (at frozen center threshold):", json.dumps(m_all_center, indent=2))


if __name__ == "__main__":
    main()

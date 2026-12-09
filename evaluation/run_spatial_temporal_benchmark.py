"""Controlled Spatial & Temporal Forgery Verification Benchmark (Traditional CV Only).

Follows Sections 3, 4, and 11 of Video_Forgery_Detection_Updated.md:
- Clearly labelled `dataset="synthetic_controlled"`, `is_synthetic=True` (kept strictly
  separate from genuine benchmarks like CSVTED / VideoSham / FaceForensics++).
- Evaluates each detector independently (splicing, copy-move, frame manipulation,
  and optical flow) on authentic controls (unedited + brightness + recompression)
  vs. targeted manipulations.
- Measures Precision, Recall, F1-score, FPR, Confusion Matrix, Inconclusive rate,
  average runtime (s/video), and peak traced memory (MB/video).
- Strictly NO deep learning.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detection import (
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    analyze_copy_move,
    analyze_frame_manipulation,
    analyze_splicing,
    analyze_temporal_consistency,
)
from evaluation import compute_classification_metrics
from video_processing import ExtractionConfig, extract_frames, extract_metadata


def _write_mp4(path: Path, frames: List[np.ndarray], fps: float = 20.0) -> None:
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened(), f"Failed to write {path}"
    for f in frames:
        vw.write(f)
    vw.release()


def _load_real_authentic_frames(n_frames: int = 60, size: Tuple[int, int] = (384, 288)) -> List[np.ndarray]:
    """Load real authentic frames from datasets/sample_test/original_035.mp4."""
    src = ROOT / "datasets" / "sample_test" / "original_035.mp4"
    if not src.exists():
        return _make_textured_scene(n_frames=n_frames, size=size, seed=99)
    cap = cv2.VideoCapture(str(src))
    frames: List[np.ndarray] = []
    while len(frames) < n_frames:
        ok, f = cap.read()
        if not ok or f is None:
            break
        frames.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA))
    cap.release()
    return frames if len(frames) >= 30 else _make_textured_scene(n_frames=n_frames, size=size, seed=99)


def _make_textured_scene(n_frames: int = 60, size: Tuple[int, int] = (384, 288), seed: int = 0) -> List[np.ndarray]:
    """Procedural smoothly panning natural-like textured scene for controlled verification."""
    rng = np.random.RandomState(seed)
    w, h = size
    # Multi-scale smooth + medium texture (realistic keypoint density, low noise variance)
    coarse = cv2.resize(rng.randint(50, 210, (h // 4, w // 4, 3), dtype=np.uint8), (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.randint(0, 40, (h * 2, w * 2, 3), dtype=np.uint8), (0, 0), 1.4)
    bg = np.clip(coarse.astype(np.int16) + fine.astype(np.int16) - 20, 0, 255).astype(np.uint8)
    # Add geometric landmarks for natural SIFT keypoints without periodic grid artifacts
    for _ in range(25):
        cx, cy = int(rng.randint(40, w * 2 - 40)), int(rng.randint(40, h * 2 - 40))
        rad = int(rng.randint(10, 28))
        col = tuple(int(c) for c in rng.randint(40, 230, 3))
        cv2.circle(bg, (cx, cy), rad, col, -1)
        cv2.circle(bg, (cx, cy), rad, (30, 30, 30), 2)

    frames = []
    for t in range(n_frames):
        x = int(t * 2.5) % (w - 1)
        y = int(t * 1.2) % (h - 1)
        f = bg[y : y + h, x : x + w].copy()
        # Smoothly moving foreground object
        cv2.rectangle(f, (30 + t * 3, 180), (70 + t * 3, 220), (40, 180, 240), -1)
        cv2.rectangle(f, (30 + t * 3, 180), (70 + t * 3, 220), (20, 40, 60), 2)
        frames.append(f)
    return frames


def _build_controlled_dataset(work_dir: Path) -> pd.DataFrame:
    """Create 36 balanced synthetic_controlled clips across all 4 categories."""
    sources: Dict[str, List[np.ndarray]] = {
        "real_orig035": _load_real_authentic_frames(n_frames=60),
        "scene_a": _make_textured_scene(n_frames=60, seed=11),
        "scene_b": _make_textured_scene(n_frames=60, seed=22),
        "scene_c": _make_textured_scene(n_frames=60, seed=33),
    }

    rows: List[Dict[str, Any]] = []
    vid_dir = work_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    # 1. Authentic Control Clips (12 clips: 4 unedited + 4 brightness + 4 recompressed/resized)
    for src_id, frames in sources.items():
        # Unedited
        p0 = vid_dir / f"auth_{src_id}_clean.mp4"
        _write_mp4(p0, frames)
        rows.append({"video_id": p0.stem, "path": str(p0), "source_video_id": src_id, "category": "authentic_control", "subtype": "unedited", "label": 0})

        # Mild brightness perturbation (+20)
        p1 = vid_dir / f"auth_{src_id}_bright.mp4"
        bright = [np.clip(f.astype(np.int16) + 20, 0, 255).astype(np.uint8) for f in frames]
        _write_mp4(p1, bright)
        rows.append({"video_id": p1.stem, "path": str(p1), "source_video_id": src_id, "category": "authentic_control", "subtype": "brightness_plus20", "label": 0})

        # Mild resize + recompression (0.75x -> 1.0x)
        p2 = vid_dir / f"auth_{src_id}_recomp.mp4"
        recomp = [
            cv2.resize(
                cv2.resize(f, (int(f.shape[1] * 0.75), int(f.shape[0] * 0.75)), interpolation=cv2.INTER_AREA),
                (f.shape[1], f.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            for f in frames
        ]
        _write_mp4(p2, recomp)
        rows.append({"video_id": p2.stem, "path": str(p2), "source_video_id": src_id, "category": "authentic_control", "subtype": "resize_recomp", "label": 0})

    # 2. Spatial Splicing Clips (8 clips: foreign high-noise/different-source patch pasted across frames)
    rng = np.random.RandomState(77)
    for idx, (src_id, frames) in enumerate(sources.items()):
        for variant in ("high_noise_patch", "foreign_donor_patch"):
            spliced = []
            for f in frames:
                c = f.copy()
                h, w = c.shape[:2]
                ph, pw = 112, 112
                y0, x0 = 64, 128
                if variant == "high_noise_patch":
                    patch = np.clip(
                        c[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32) + rng.normal(0, 32.0, (ph, pw, 3)),
                        0,
                        255,
                    ).astype(np.uint8)
                else:
                    donor = sources["scene_c" if src_id != "scene_c" else "scene_a"][0]
                    patch = np.clip(
                        donor[40 : 40 + ph, 40 : 40 + pw].astype(np.float32) + rng.normal(0, 26.0, (ph, pw, 3)),
                        0,
                        255,
                    ).astype(np.uint8)
                c[y0 : y0 + ph, x0 : x0 + pw] = patch
                spliced.append(c)
            p = vid_dir / f"splice_{src_id}_{variant}.mp4"
            _write_mp4(p, spliced)
            rows.append({"video_id": p.stem, "path": str(p), "source_video_id": src_id, "category": "spatial_splicing", "subtype": variant, "label": 1})

    # 3. Spatial Copy-Move Clips (8 clips: 4 within-frame region clone + 4 cross-frame repeated segment)
    for src_id, frames in sources.items():
        # Within-frame region clone
        cm_frames = []
        for f in frames:
            c = f.copy()
            c[140:236, 220:332] = c[20:116, 20:132].copy()
            cm_frames.append(c)
        p_reg = vid_dir / f"copymove_{src_id}_region.mp4"
        _write_mp4(p_reg, cm_frames)
        rows.append({"video_id": p_reg.stem, "path": str(p_reg), "source_video_id": src_id, "category": "spatial_copy_move", "subtype": "within_frame_region", "label": 1})

        # Cross-frame repeated segment (repeat frames 8..20 at 36..48)
        seg_frames = [f.copy() for f in frames]
        seg_frames[36:48] = [f.copy() for f in seg_frames[8:20]]
        p_seg = vid_dir / f"copymove_{src_id}_segment.mp4"
        _write_mp4(p_seg, seg_frames)
        rows.append({"video_id": p_seg.stem, "path": str(p_seg), "source_video_id": src_id, "category": "spatial_copy_move", "subtype": "repeated_segment", "label": 1})

    # 4. Temporal Frame Manipulation Clips (8 clips: duplication, deletion/drop, insertion/reordering)
    for idx, (src_id, frames) in enumerate(sources.items()):
        # Variant A: Frame duplication (freeze/duplicate 3 frames inside motion)
        dup = [f.copy() for f in frames]
        dup[20] = dup[19].copy()
        dup[21] = dup[19].copy()
        dup[40] = dup[39].copy()
        p_dup = vid_dir / f"temp_{src_id}_duplication.mp4"
        _write_mp4(p_dup, dup)
        rows.append({"video_id": p_dup.stem, "path": str(p_dup), "source_video_id": src_id, "category": "temporal_frame_manipulation", "subtype": "frame_duplication", "label": 1})

        # Variant B: Frame deletion + foreign frame insertion/reordering (alternating across sources)
        if idx % 2 == 0:
            # Drop 18 frames mid-motion at two points
            dropped = [f.copy() for f in frames[:15]] + [f.copy() for f in frames[30:45]] + [f.copy() for f in frames[52:]]
            sub_name = "frame_deletion"
            p_b = vid_dir / f"temp_{src_id}_deletion.mp4"
            _write_mp4(p_b, dropped)
        else:
            # Insert/reorder foreign frames at frames 18 and 42
            ins = [f.copy() for f in frames]
            ins[18] = np.flipud(np.fliplr(ins[18]))
            ins[42] = 255 - ins[42]
            sub_name = "frame_insertion_reorder"
            p_b = vid_dir / f"temp_{src_id}_insertion.mp4"
            _write_mp4(p_b, ins)
        rows.append({"video_id": p_b.stem, "path": str(p_b), "source_video_id": src_id, "category": "temporal_frame_manipulation", "subtype": sub_name, "label": 1})

    df = pd.DataFrame(rows)
    df["dataset"] = "synthetic_controlled"
    df["is_synthetic"] = True
    return df


def _eval_detector_on_subset(
    df: pd.DataFrame,
    target_category: str,
    detector_key: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run one detector independently on authentic_control vs target_category."""
    sub = df[df["category"].isin(["authentic_control", target_category])].copy()
    per_video: List[Dict[str, Any]] = []
    runtimes: List[float] = []
    peak_mems_mb: List[float] = []

    for row in sub.itertuples():
        tracemalloc.start()
        t0 = time.perf_counter()

        meta = extract_metadata(row.path)
        if detector_key == "splicing_noise_texture_color":
            frames = extract_frames(row.path, ExtractionConfig(frame_step=6, max_frames=10), metadata=meta)
            res = analyze_splicing(frames)
        elif detector_key == "copy_move_sift_ransac":
            frames = extract_frames(row.path, ExtractionConfig(frame_step=8, max_frames=8), metadata=meta)
            res = analyze_copy_move(frames, video_path=row.path, fps=meta.fps)
        elif detector_key == "frame_manipulation_diff_hist_dhash":
            res = analyze_frame_manipulation(row.path, fps=meta.fps, max_frames=300)
        elif detector_key == "temporal_optical_flow":
            # Dense sampling (every 2nd frame) for optical-flow motion continuity
            frames = extract_frames(row.path, ExtractionConfig(frame_step=2, max_frames=30), metadata=meta)
            res = analyze_temporal_consistency(frames)
        else:
            raise ValueError(f"Unknown detector: {detector_key}")

        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        runtimes.append(elapsed)
        peak_mems_mb.append(peak_bytes / 1e6)
        per_video.append(
            {
                "detector": detector_key,
                "video_id": row.video_id,
                "source_video_id": row.source_video_id,
                "category": row.category,
                "subtype": row.subtype,
                "label": int(row.category == target_category),
                "status": res.status,
                "pred_binary": int(res.status == STATUS_SUSPICIOUS),
                "indicator_score": round(float(res.indicator_score), 4),
                "runtime_sec": round(elapsed, 4),
                "peak_mem_mb": round(peak_bytes / 1e6, 2),
                "summary": res.summary,
            }
        )

    pv_df = pd.DataFrame(per_video)
    m = compute_classification_metrics(
        pv_df["label"].values,
        pv_df["pred_binary"].values,
        pv_df["indicator_score"].values,
    )
    inc_pct = round(float((pv_df["status"] == STATUS_INCONCLUSIVE).mean() * 100.0), 2)

    # Identify failure cases (FP, FN, or Inconclusive)
    failures = [
        {
            "video_id": r["video_id"],
            "subtype": r["subtype"],
            "label": r["label"],
            "status": r["status"],
            "indicator_score": r["indicator_score"],
            "summary": r["summary"],
        }
        for r in per_video
        if (r["label"] == 1 and r["pred_binary"] == 0)
        or (r["label"] == 0 and r["pred_binary"] == 1)
        or r["status"] == STATUS_INCONCLUSIVE
    ]

    summary = {
        "detector_name": detector_key,
        "target_category": target_category,
        "n_authentic": int((pv_df["label"] == 0).sum()),
        "n_manipulated": int((pv_df["label"] == 1).sum()),
        "precision": m["precision"],
        "recall": m["recall"],
        "f1_score": m["f1_score"],
        "fpr": m["fpr"],
        "inconclusive_pct": inc_pct,
        "confusion_matrix": m["confusion_matrix"],
        "roc_auc": m["roc_auc"],
        "avg_runtime_sec": round(float(np.mean(runtimes)), 4),
        "avg_peak_mem_mb": round(float(np.mean(peak_mems_mb)), 2),
        "failure_and_inconclusive_cases": failures,
    }
    return summary, per_video


def main() -> None:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        manifest = _build_controlled_dataset(Path(tmp))
        print(f"Built synthetic_controlled benchmark: {len(manifest)} clips")
        print(manifest.groupby(["category", "subtype"]).size().to_string())

        det_plan = [
            ("splicing_noise_texture_color", "spatial_splicing"),
            ("copy_move_sift_ransac", "spatial_copy_move"),
            ("frame_manipulation_diff_hist_dhash", "temporal_frame_manipulation"),
            ("temporal_optical_flow", "temporal_frame_manipulation"),
        ]

        summaries = []
        all_rows = []
        for det_key, cat in det_plan:
            print(f"\nEvaluating {det_key} on authentic_control vs {cat}...")
            s, rows = _eval_detector_on_subset(manifest, cat, det_key)
            summaries.append(s)
            all_rows.extend(rows)

    out_json = ROOT / "reports" / "spatial_temporal_evaluation.json"
    out_csv = ROOT / "reports" / "spatial_temporal_evaluation.csv"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "dataset": "synthetic_controlled",
        "is_synthetic": True,
        "deep_learning_used": False,
        "note": (
            "Controlled synthetic & perturbation verification set (derived from real original_035.mp4 "
            "plus 3 procedural moving scenes). Reported strictly separately from genuine benchmarks "
            "(CSVTED, VideoSham, FaceForensics++)."
        ),
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "detectors": summaries,
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)

    print(f"\nSaved JSON to {out_json} and CSV to {out_csv}")
    print("\n=== PER-DETECTOR SUMMARY TABLE (synthetic_controlled) ===")
    tbl = pd.DataFrame(
        [
            {
                "detector": s["detector_name"],
                "precision": s["precision"],
                "recall": s["recall"],
                "f1": s["f1_score"],
                "fpr": s["fpr"],
                "inconclusive%": s["inconclusive_pct"],
                "TN/FP/FN/TP": f"{s['confusion_matrix']['tn']}/{s['confusion_matrix']['fp']}/{s['confusion_matrix']['fn']}/{s['confusion_matrix']['tp']}",
                "avg_sec": s["avg_runtime_sec"],
                "peak_MB": s["avg_peak_mem_mb"],
            }
            for s in summaries
        ]
    )
    print(tbl.to_string(index=False))

    print("\n=== FAILURE & INCONCLUSIVE CASES ===")
    for s in summaries:
        print(f"\n[{s['detector_name']}] ({len(s['failure_and_inconclusive_cases'])} cases):")
        for fc in s["failure_and_inconclusive_cases"]:
            print(f"  - {fc['video_id']} ({fc['subtype']}, label={fc['label']}) -> {fc['status']} (score={fc['indicator_score']}): {fc['summary']}")


if __name__ == "__main__":
    main()

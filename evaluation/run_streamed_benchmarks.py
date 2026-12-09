"""Zero-download streamed classical CV benchmark for CSVTED and VideoSham.

Streams individual compact videos (<= max_file_mb) over HTTP Range requests,
runs the classical spatial and temporal detectors, deletes each temp video
immediately, and saves a per-dataset / per-category JSON report.
Strictly NO deep learning.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datasets.remote_streaming import (
    HTTPRangeFile,
    REMOTE_ARCHIVES,
    stream_remote_zip_member,
)
from detection import (
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    analyze_copy_move,
    analyze_frame_manipulation,
    analyze_splicing,
    analyze_temporal_consistency,
)
from video_processing import ExtractionConfig, extract_frames, extract_metadata

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def list_compact_zip_videos(url: str, max_file_mb: float = 20.0) -> List[Tuple[str, int]]:
    """List video entries in a remote ZIP with uncompressed size <= max_file_mb."""
    max_bytes = int(max_file_mb * 1e6)
    out: List[Tuple[str, int]] = []
    with HTTPRangeFile(url) as fh, zipfile.ZipFile(fh) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.endswith("/") or "__MACOSX" in name:
                continue
            if Path(name).suffix.lower() in VIDEO_EXTS and 0 < info.file_size <= max_bytes:
                out.append((name, info.file_size))
    out.sort(key=lambda x: x[1])
    return out


def evaluate_video_classical(video_path: Path) -> Dict[str, Any]:
    """Run spatial + temporal classical detectors on one video."""
    meta = extract_metadata(video_path)
    frames = extract_frames(
        video_path,
        ExtractionConfig(sample_every_sec=0.5, max_frames=12),
        metadata=meta,
    )
    sp = analyze_splicing(frames)
    cm = analyze_copy_move(frames, video_path=video_path, fps=meta.fps)
    fm = analyze_frame_manipulation(video_path, fps=meta.fps, max_frames=350)
    tf = analyze_temporal_consistency(frames)
    return {
        "splicing_status": sp.status,
        "splicing_score": sp.indicator_score,
        "copy_move_status": cm.status,
        "copy_move_score": cm.indicator_score,
        "frame_manip_status": fm.status,
        "frame_manip_score": fm.indicator_score,
        "optical_flow_status": tf.status,
        "optical_flow_score": tf.indicator_score,
        "any_spatial_or_temporal_suspicious": int(
            STATUS_SUSPICIOUS in {sp.status, cm.status, fm.status, tf.status}
        ),
    }


def summarize_binary(df: pd.DataFrame, status_col: str, pos_category: str) -> Dict[str, Any]:
    sub = df[df["category"].isin(["original", pos_category])]
    y = (sub["category"] == pos_category).astype(int).values
    statuses = sub[status_col].values
    inc_pct = round(float((statuses == STATUS_INCONCLUSIVE).mean() * 100.0), 1)
    p = (statuses == STATUS_SUSPICIOUS).astype(int)
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    prec = round(tp / max(tp + fp, 1), 4)
    rec = round(tp / max(tp + fn, 1), 4)
    f1 = round(2 * prec * rec / max(prec + rec, 1e-9), 4)
    fpr = round(fp / max(tn + fp, 1), 4)
    return {
        "n_total": int(len(sub)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fpr,
        "inconclusive_pct": inc_pct,
    }


def run_csvted_benchmark(n_per_cat: int = 5) -> Dict[str, Any]:
    spatial_vids = list_compact_zip_videos(REMOTE_ARCHIVES["CSVTED"]["spatial_tampering"], max_file_mb=25.0)
    cm_vids = [m for m, _ in spatial_vids if "copy-move" in m.lower()][:n_per_cat]
    sp_vids = [m for m, _ in spatial_vids if "splicing" in m.lower()][:n_per_cat]
    del_vids = [m for m, _ in list_compact_zip_videos(REMOTE_ARCHIVES["CSVTED"]["eop_deletion"], max_file_mb=20.0)][:n_per_cat]
    orig_vids = [m for m, _ in list_compact_zip_videos(REMOTE_ARCHIVES["CSVTED"]["original"], max_file_mb=20.0)][:n_per_cat]

    plan = (
        [(REMOTE_ARCHIVES["CSVTED"]["original"], m, "original", 0) for m in orig_vids]
        + [(REMOTE_ARCHIVES["CSVTED"]["spatial_tampering"], m, "copy_move", 1) for m in cm_vids]
        + [(REMOTE_ARCHIVES["CSVTED"]["spatial_tampering"], m, "splicing", 1) for m in sp_vids]
        + [(REMOTE_ARCHIVES["CSVTED"]["eop_deletion"], m, "frame_deletion", 1) for m in del_vids]
    )

    rows = []
    for url, member, cat, lab in plan:
        print(f"  [CSVTED:{cat}] streaming {Path(member).name}...", flush=True)
        with stream_remote_zip_member(url, member) as vp:
            res = evaluate_video_classical(vp)
        rows.append({"video": Path(member).name, "category": cat, "label": lab, **res})

    df = pd.DataFrame(rows)
    return {
        "n_videos_evaluated": int(len(df)),
        "counts_by_category": df["category"].value_counts().to_dict(),
        "copy_move_detector": summarize_binary(df, "copy_move_status", "copy_move"),
        "splicing_detector": summarize_binary(df, "splicing_status", "splicing"),
        "frame_manip_on_deletion": summarize_binary(df, "frame_manip_status", "frame_deletion"),
        "optical_flow_on_deletion": summarize_binary(df, "optical_flow_status", "frame_deletion"),
    }


def run_videosham_benchmark(n_pairs: int = 5) -> Dict[str, Any]:
    uned_list = list_compact_zip_videos(REMOTE_ARCHIVES["VideoSham"]["unedited_part1"], max_file_mb=20.0)
    proc_list = list_compact_zip_videos(REMOTE_ARCHIVES["VideoSham"]["processed_part1"], max_file_mb=20.0)

    def _base_id(member: str) -> str:
        s = Path(member).stem
        for suf in ("_processed", "_unedited", "_original"):
            s = s.replace(suf, "")
        return s.strip()

    proc_map = {_base_id(m): m for m, _ in proc_list}
    pairs: List[Tuple[str, str]] = []
    for m, _ in uned_list:
        bid = _base_id(m)
        if bid in proc_map:
            pairs.append((m, proc_map[bid]))
        if len(pairs) >= n_pairs:
            break

    if not pairs:
        return {"error": f"No matched VideoSham pairs found (uned={len(uned_list)}, proc={len(proc_list)})."}

    rows = []
    for orig_m, proc_m in pairs:
        print(f"  [VideoSham] streaming pair {Path(orig_m).name} / {Path(proc_m).name}...", flush=True)
        with stream_remote_zip_member(REMOTE_ARCHIVES["VideoSham"]["unedited_part1"], orig_m) as vp:
            r0 = evaluate_video_classical(vp)
        rows.append({"video": Path(orig_m).name, "category": "original", "label": 0, **r0})
        with stream_remote_zip_member(REMOTE_ARCHIVES["VideoSham"]["processed_part1"], proc_m) as vp:
            r1 = evaluate_video_classical(vp)
        rows.append({"video": Path(proc_m).name, "category": "manipulated", "label": 1, **r1})

    df = pd.DataFrame(rows)
    y = df["label"].values
    p = df["any_spatial_or_temporal_suspicious"].values
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    prec = round(tp / max(tp + fp, 1), 4)
    rec = round(tp / max(tp + fn, 1), 4)
    f1 = round(2 * prec * rec / max(prec + rec, 1e-9), 4)
    fpr = round(fp / max(tn + fp, 1), 4)
    return {
        "n_pairs_evaluated": len(pairs),
        "combined_spatial_temporal": {
            "n_total": int(len(df)),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "fpr": fpr,
        },
        "splicing_only": summarize_binary(df, "splicing_status", "manipulated"),
        "frame_manip_only": summarize_binary(df, "frame_manip_status", "manipulated"),
        "optical_flow_only": summarize_binary(df, "optical_flow_status", "manipulated"),
    }


def main() -> None:
    t0 = time.perf_counter()
    out_path = ROOT / "reports" / "csvted_videosham_classical_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "deep_learning_used": False,
        "streaming_mode": "HTTP Range remote ZIP streaming (0 MB permanently stored on disk)",
    }

    print("Running zero-download streamed classical benchmark on CSVTED...", flush=True)
    report["CSVTED"] = run_csvted_benchmark(n_per_cat=5)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("CSVTED benchmark saved.", flush=True)

    print("Running zero-download streamed classical benchmark on VideoSham...", flush=True)
    report["VideoSham"] = run_videosham_benchmark(n_pairs=5)
    report["runtime_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved full report to:", out_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Build verified, category-separated CSV manifests for downloaded public datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DATASETS_ROOT = Path(__file__).resolve().parent
MANIFEST_DIR = DATASETS_ROOT / "manifests"


def build_videosham_manifest() -> pd.DataFrame:
    vdir = DATASETS_ROOT / "VideoSham"
    csv_path = vdir / "VideoSourceandEdits.csv"
    if not csv_path.exists():
        return pd.DataFrame()

    meta = pd.read_csv(csv_path)
    meta["stem"] = meta["Video-Name"].astype(str).str.replace(".mp4", "", regex=False).str.strip()
    meta_by_stem = meta.set_index("stem").to_dict(orient="index")

    rows = []
    for p in sorted(vdir.glob("*.mp4")):
        is_proc = p.stem.endswith("_processed")
        base_stem = p.stem.replace("_processed", "")
        info = meta_by_stem.get(base_stem, {})
        source_id = str(info.get("Name/Id in source dataset") or base_stem)
        manip = str(info.get("Manipulation") or "unknown") if is_proc else "authentic"
        rows.append(
            {
                "video_id": f"videosham_{p.stem}",
                "path": str(p),
                "source_video_id": source_id,
                "label": 1 if is_proc else 0,
                "dataset": "VideoSham",
                "manipulation_category": manip,
                "is_synthetic": False,
            }
        )
    df = pd.DataFrame(rows)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST_DIR / "videosham_manifest.csv", index=False)
    return df


def build_csvted_manifest() -> pd.DataFrame:
    cdir = DATASETS_ROOT / "CSVTED"
    if not cdir.exists():
        return pd.DataFrame()

    rows = []
    for p in sorted(cdir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        parent_name = p.parent.name.lower()
        if "copy-move" in parent_name:
            cat = "copy_move"
        elif "splicing" in parent_name:
            cat = "splicing"
        elif "deletion" in parent_name:
            cat = "frame_deletion"
        elif "duplication" in parent_name:
            cat = "frame_duplication"
        elif "insertion" in parent_name:
            cat = "frame_insertion"
        elif "original" in parent_name:
            cat = "authentic"
        else:
            cat = parent_name
        label = 0 if cat == "authentic" else 1
        rows.append(
            {
                "video_id": f"csvted_{p.stem}",
                "path": str(p),
                "source_video_id": p.stem.split("_")[-1],
                "label": label,
                "dataset": "CSVTED",
                "manipulation_category": cat,
                "is_synthetic": False,
            }
        )
    df = pd.DataFrame(rows)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST_DIR / "csvted_manifest.csv", index=False)
    return df


def build_davis_manifest() -> pd.DataFrame:
    ddir = DATASETS_ROOT / "DAVIS2017" / "DAVIS"
    img_root = ddir / "JPEGImages" / "480p"
    ann_root = ddir / "Annotations" / "480p"
    if not img_root.exists():
        return pd.DataFrame()

    rows = []
    for seq in sorted(img_root.iterdir()):
        if not seq.is_dir():
            continue
        frames = sorted(seq.glob("*.jpg"))
        masks = sorted((ann_root / seq.name).glob("*.png")) if (ann_root / seq.name).exists() else []
        rows.append(
            {
                "sequence_id": seq.name,
                "frames_dir": str(seq),
                "masks_dir": str(ann_root / seq.name),
                "n_frames": len(frames),
                "n_masks": len(masks),
                "dataset": "DAVIS2017",
                "is_synthetic_source": True,
            }
        )
    df = pd.DataFrame(rows)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST_DIR / "davis2017_sequences.csv", index=False)
    return df


if __name__ == "__main__":
    vs = build_videosham_manifest()
    cs = build_csvted_manifest()
    dv = build_davis_manifest()
    print(f"VideoSham: {len(vs)} videos (real={int((vs.label==0).sum()) if len(vs) else 0}, fake={int((vs.label==1).sum()) if len(vs) else 0})")
    if len(vs):
        print(vs["manipulation_category"].value_counts().to_string())
    print(f"\nCSVTED: {len(cs)} videos")
    if len(cs):
        print(cs["manipulation_category"].value_counts().to_string())
    print(f"\nDAVIS 2017: {len(dv)} sequences")

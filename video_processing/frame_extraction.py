"""Configurable frame extraction preserving exact frame indices and timestamps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

import cv2
import numpy as np

from .metadata_extraction import VideoMetadata, extract_metadata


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

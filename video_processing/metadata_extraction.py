"""Video metadata extraction using OpenCV."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Union

import cv2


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

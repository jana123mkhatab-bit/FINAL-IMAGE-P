"""Video file validation using OpenCV."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Union

import cv2

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@dataclass
class ValidationResult:
    """Outcome of validating a candidate video file."""

    is_valid: bool
    path: str
    error: str = ""
    warnings: List[str] = field(default_factory=list)
    file_size_bytes: int = 0
    extension: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def validate_video(
    video_path: Union[str, Path],
    allowed_extensions: set[str] | None = None,
) -> ValidationResult:
    """Validate that a video file exists, has a supported extension, and is readable."""
    p = Path(video_path)
    ext = p.suffix.lower()
    allowed = allowed_extensions or SUPPORTED_EXTENSIONS

    if not p.exists():
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error=f"File does not exist: {p}",
            extension=ext,
        )

    if not p.is_file():
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error=f"Path is not a regular file: {p}",
            extension=ext,
        )

    size = p.stat().st_size
    if size == 0:
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error="Video file is empty (0 bytes).",
            file_size_bytes=0,
            extension=ext,
        )

    if ext not in allowed:
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error=f"Unsupported video extension '{ext}'. Supported: {sorted(allowed)}.",
            file_size_bytes=size,
            extension=ext,
        )

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error="OpenCV could not open the video file (corrupted or unsupported codec).",
            file_size_bytes=size,
            extension=ext,
        )

    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()

    if not ok or frame is None or frame.size == 0:
        return ValidationResult(
            is_valid=False,
            path=str(p),
            error="Video opened, but the first frame could not be decoded.",
            file_size_bytes=size,
            extension=ext,
        )

    warnings: List[str] = []
    if fps is None or fps <= 0 or fps > 240:
        warnings.append(f"Suspicious or missing FPS header ({fps}); fallback FPS may be used.")
    if frame_count is None or frame_count <= 0:
        warnings.append("Frame count header missing or zero; frames will be counted sequentially.")

    return ValidationResult(
        is_valid=True,
        path=str(p),
        warnings=warnings,
        file_size_bytes=size,
        extension=ext,
    )

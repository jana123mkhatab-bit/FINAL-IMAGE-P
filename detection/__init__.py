"""Independent classical forgery detectors."""

from .ai_face_manipulation import (
    analyze_ai_face_manipulation,
    detect_ai_face_manipulation,
    load_face_manipulation_config,
)
from .copy_move_detection import (
    analyze_copy_move,
    detect_copy_move_in_frame,
    detect_repeated_segments,
)
from .evidence import (
    STATUS_CLEAN,
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    DetectorResult,
    FrameFinding,
)
from .frame_manipulation import analyze_frame_manipulation, compute_dhash

__all__ = [
    "STATUS_CLEAN",
    "STATUS_INCONCLUSIVE",
    "STATUS_SUSPICIOUS",
    "DetectorResult",
    "FrameFinding",
    "detect_copy_move_in_frame",
    "detect_repeated_segments",
    "analyze_copy_move",
    "compute_dhash",
    "analyze_frame_manipulation",
    "analyze_ai_face_manipulation",
    "detect_ai_face_manipulation",
    "load_face_manipulation_config",
]

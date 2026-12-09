"""Video input validation, metadata extraction, frame sampling, and preprocessing."""

from .video_validation import SUPPORTED_EXTENSIONS, ValidationResult, validate_video
from .metadata_extraction import VideoMetadata, extract_metadata
from .frame_extraction import (
    ExtractionConfig,
    FrameRecord,
    compute_sample_indices,
    extract_around_indices,
    extract_frames,
)
from .preprocessing import (
    compute_color_histogram,
    resize_preserve_aspect,
    to_grayscale,
    to_hsv,
    to_lab,
    to_rgb,
    to_ycrcb,
)

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "ValidationResult",
    "validate_video",
    "VideoMetadata",
    "extract_metadata",
    "ExtractionConfig",
    "FrameRecord",
    "compute_sample_indices",
    "extract_frames",
    "extract_around_indices",
    "resize_preserve_aspect",
    "to_grayscale",
    "to_rgb",
    "to_ycrcb",
    "to_hsv",
    "to_lab",
    "compute_color_histogram",
]

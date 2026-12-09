"""Classical low-level forensic analysis primitives (no deep learning)."""

from .noise_analysis import (
    block_noise_variance_map,
    extract_noise_residual,
    noise_inconsistency_score,
)
from .frequency_analysis import (
    compute_fft_magnitude,
    frequency_statistics,
    radial_frequency_profile,
)
from .texture_analysis import (
    block_texture_inconsistency,
    compute_lbp_map,
    texture_summary,
)
from .optical_flow_analysis import (
    compute_dense_optical_flow,
    flow_motion_series,
)
from .facial_landmark_analysis import (
    ClassicalFaceAnalyzer,
    FaceFrameMetrics,
)

__all__ = [
    "extract_noise_residual",
    "block_noise_variance_map",
    "noise_inconsistency_score",
    "compute_fft_magnitude",
    "radial_frequency_profile",
    "frequency_statistics",
    "compute_lbp_map",
    "texture_summary",
    "block_texture_inconsistency",
    "compute_dense_optical_flow",
    "flow_motion_series",
    "ClassicalFaceAnalyzer",
    "FaceFrameMetrics",
]

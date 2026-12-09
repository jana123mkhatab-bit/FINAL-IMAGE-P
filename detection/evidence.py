"""Shared evidence structures returned by all classical detectors."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

STATUS_CLEAN = "No manipulation indicators detected"
STATUS_SUSPICIOUS = "Potentially manipulated"
STATUS_INCONCLUSIVE = "Inconclusive"


@dataclass
class FrameFinding:
    """Single frame-level forensic indicator."""

    frame_index: int
    timestamp_sec: float
    method: str
    indicator_score: float  # Uncalibrated measurement/indicator, NOT a probability
    reason: str
    measurements: Dict[str, Any] = field(default_factory=dict)
    bbox: Optional[Tuple[int, int, int, int]] = None
    localization_supported: bool = False
    # Kept out of JSON serialization; used by evidence_visualization
    heatmap: Optional[np.ndarray] = field(default=None, repr=False)
    mask: Optional[np.ndarray] = field(default=None, repr=False)
    matches: Optional[List[Tuple[List[float], List[float]]]] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "timestamp_sec": float(self.timestamp_sec),
            "method": self.method,
            "indicator_score": round(float(self.indicator_score), 4),
            "reason": self.reason,
            "measurements": self.measurements,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "localization_supported": self.localization_supported,
        }


@dataclass
class DetectorResult:
    """Aggregated output of a single detector module on one video."""

    category: str  # "spatial", "temporal", or "ai_face"
    detector_name: str
    status: str  # STATUS_CLEAN | STATUS_SUSPICIOUS | STATUS_INCONCLUSIVE
    indicator_score: float
    summary: str
    findings: List[FrameFinding] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "detector_name": self.detector_name,
            "status": self.status,
            "indicator_score": round(float(self.indicator_score), 4),
            "summary": self.summary,
            "findings": [f.to_dict() for f in self.findings],
            "metrics": self.metrics,
            "limitations": self.limitations,
        }

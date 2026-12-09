"""Evaluation metrics, leakage-safe splitting, and bias/robustness audit runner."""

from .metrics import (
    compute_classification_metrics,
    evaluate_by_group,
    tune_threshold_on_validation,
)
from .evaluation_runner import (
    assert_no_source_leakage,
    audit_metadata_shortcut,
    check_technical_properties,
    run_evaluation,
    run_robustness_audit,
    split_by_source_video,
)

__all__ = [
    "compute_classification_metrics",
    "tune_threshold_on_validation",
    "evaluate_by_group",
    "split_by_source_video",
    "assert_no_source_leakage",
    "check_technical_properties",
    "audit_metadata_shortcut",
    "run_evaluation",
    "run_robustness_audit",
]

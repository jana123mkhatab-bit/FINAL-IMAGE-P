"""Evidence visualization, cautious decision logic, and JSON/HTML reporting."""

from .evidence_visualization import (
    overlay_bbox,
    overlay_copy_move,
    overlay_heatmap,
    render_finding_image,
    save_finding_visualizations,
    save_temporal_plot,
)
from .report_generator import (
    PipelineConfig,
    VideoForensicsPipeline,
    combine_detector_results,
    save_html_report,
    save_json_report,
)

__all__ = [
    "overlay_heatmap",
    "overlay_copy_move",
    "overlay_bbox",
    "render_finding_image",
    "save_finding_visualizations",
    "save_temporal_plot",
    "PipelineConfig",
    "VideoForensicsPipeline",
    "combine_detector_results",
    "save_json_report",
    "save_html_report",
]

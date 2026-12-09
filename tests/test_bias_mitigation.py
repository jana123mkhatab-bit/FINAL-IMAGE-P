"""Unit tests verifying bias-mitigation guards and robustness audits."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd

from analysis import ClassicalFaceAnalyzer
from detection import (
    STATUS_INCONCLUSIVE,
    analyze_copy_move,
    analyze_splicing,
    detect_copy_move_in_frame,
)
from evaluation import audit_metadata_shortcut, run_robustness_audit
from reporting import PipelineConfig, VideoForensicsPipeline
from tests.test_reporting import _make_video
from video_processing import FrameRecord


def _draw_synthetic_face(bgr_tone: tuple[int, int, int]) -> np.ndarray:
    """Draw a frontal oval head with paired eyes in an arbitrary color tone."""
    img = np.full((240, 320, 3), 230, dtype=np.uint8)
    # Oval face
    cv2.ellipse(img, (160, 120), (50, 65), 0, 0, 360, bgr_tone, -1)
    cv2.ellipse(img, (160, 120), (50, 65), 0, 0, 360, (40, 40, 40), 2)
    # Eyes (darker than face tone regardless of skin color)
    eye_col = tuple(max(0, int(c * 0.2)) for c in bgr_tone)
    cv2.circle(img, (140, 102), 7, eye_col, -1)
    cv2.circle(img, (180, 102), 7, eye_col, -1)
    # Mouth
    cv2.ellipse(img, (160, 152), (16, 6), 0, 0, 180, eye_col, 2)
    return img


class TestBiasMitigation(unittest.TestCase):
    def test_face_detector_is_skin_color_invariant(self) -> None:
        analyzer = ClassicalFaceAnalyzer()
        analyzer.face_cascade = None
        analyzer.eye_cascade = None
        # Test light, medium, dark, and non-skin (blue) tones — luminance-symmetry
        # fallback should detect all equally without skin-hue thresholds.
        tones = [
            (180, 200, 230),  # light warm
            (100, 130, 170),  # medium
            (55, 70, 95),     # dark
            (200, 140, 90),   # non-skin blue tint
        ]
        detections = [analyzer._detect_face_luminance_fallback(_draw_synthetic_face(t)) for t in tones]
        for tone, bbox in zip(tones, detections):
            self.assertIsNotNone(bbox, f"Missed frontal face for tone {tone}")

    def test_periodic_texture_does_not_trigger_copy_move(self) -> None:
        # Global repeating brick/tile-like pattern spanning the entire frame
        tile = np.zeros((32, 32, 3), dtype=np.uint8)
        cv2.rectangle(tile, (2, 2), (28, 28), (180, 180, 180), 2)
        cv2.line(tile, (4, 16), (26, 16), (255, 255, 255), 1)
        cv2.circle(tile, (16, 10), 4, (220, 220, 220), -1)
        grid = np.tile(tile, (8, 10, 1))
        res = detect_copy_move_in_frame(grid, min_inliers=8)
        self.assertFalse(res["flagged"])

    def test_low_resolution_or_smooth_returns_inconclusive(self) -> None:
        # Tiny low-resolution frames -> splicing returns Inconclusive
        tiny_recs = [
            FrameRecord(i, i * 0.5, np.full((64, 64, 3), 128, dtype=np.uint8))
            for i in range(4)
        ]
        self.assertEqual(analyze_splicing(tiny_recs).status, STATUS_INCONCLUSIVE)

        # Smooth textureless frames (<30 keypoints) -> copy-move returns Inconclusive
        smooth_recs = [
            FrameRecord(i, i * 0.5, np.full((240, 320, 3), 120 + i, dtype=np.uint8))
            for i in range(4)
        ]
        self.assertEqual(analyze_copy_move(smooth_recs).status, STATUS_INCONCLUSIVE)

    def test_metadata_shortcut_audit_catches_confound(self) -> None:
        # Intentional confound: fake videos all have higher bitrate & resolution
        rows = []
        for i in range(20):
            lab = i % 2
            rows.append(
                {
                    "source_video_id": f"src_{i}",
                    "label": lab,
                    "width": 1280 if lab else 320,
                    "height": 720 if lab else 240,
                    "fps": 30.0,
                    "duration_sec": 5.0,
                    "bitrate_kbps": 3000.0 if lab else 400.0,
                }
            )
        audit = audit_metadata_shortcut(pd.DataFrame(rows))
        self.assertGreaterEqual(audit["shortcut_auc"], 0.9)
        self.assertIn("HIGH SHORTCUT RISK", audit["warning"])

    def test_robustness_audit_runs_across_perturbations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            clean_p = tdir / "clean.mp4"
            cm_p = tdir / "cm.mp4"
            _make_video(clean_p, copy_move=False)
            _make_video(cm_p, copy_move=True)
            manifest = pd.DataFrame(
                [
                    {
                        "path": str(clean_p),
                        "label": 0,
                        "dataset": "synthetic_audit",
                        "manipulation_category": "copy_move",
                        "is_synthetic": True,
                    },
                    {
                        "path": str(cm_p),
                        "label": 1,
                        "dataset": "synthetic_audit",
                        "manipulation_category": "copy_move",
                        "is_synthetic": True,
                    },
                ]
            )
            pipe = VideoForensicsPipeline(
                PipelineConfig(sample_every_sec=0.5, max_sampled_frames=6, save_visualizations=False)
            )
            rob = run_robustness_audit(manifest, work_dir=tdir / "rob", pipeline=pipe)
            self.assertEqual(set(rob["perturbation"]), {"original", "brightness_plus30", "brightness_minus30", "downscale_0.5x"})


if __name__ == "__main__":
    unittest.main()

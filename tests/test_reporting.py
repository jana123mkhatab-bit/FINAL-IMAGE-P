"""Unit tests for reporting, visualizations, and the end-to-end pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from video_detection.models import STATUS_CLEAN, STATUS_INCONCLUSIVE, STATUS_SUSPICIOUS
from video_detection.pipeline import PipelineConfig, VideoForensicsPipeline


def _make_video(path: Path, copy_move: bool = False) -> None:
    rng = np.random.RandomState(21)
    w, h = 320, 240
    bg = cv2.GaussianBlur(
        rng.randint(0, 255, (h * 2, w * 2, 3)).astype(np.uint8), (0, 0), 1.2
    )
    bg = cv2.normalize(bg, None, 0, 255, cv2.NORM_MINMAX)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
    for t in range(40):
        f = bg[t : t + h, t * 2 : t * 2 + w].copy()
        if copy_move:
            f[130:210, 180:280] = f[20:100, 20:120].copy()
        vw.write(f)
    vw.release()


class TestReportingAndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_pipeline_invalid_video_graceful(self) -> None:
        bad = self.tmp_dir / "bad.mp4"
        bad.write_bytes(b"corrupted")
        pipe = VideoForensicsPipeline()
        rep = pipe.analyze(bad)
        self.assertFalse(rep["validation"]["is_valid"])
        self.assertEqual(rep["decision"]["overall_classification"], STATUS_INCONCLUSIVE)

    def test_pipeline_clean_and_manipulated_reports(self) -> None:
        clean_p = self.tmp_dir / "clean.mp4"
        cm_p = self.tmp_dir / "cm.mp4"
        _make_video(clean_p, copy_move=False)
        _make_video(cm_p, copy_move=True)

        pipe = VideoForensicsPipeline(
            PipelineConfig(sample_every_sec=0.25, max_sampled_frames=10)
        )

        out_clean = self.tmp_dir / "rep_clean"
        rep_clean = pipe.analyze(clean_p, output_dir=out_clean)
        self.assertTrue(rep_clean["validation"]["is_valid"])
        self.assertEqual(rep_clean["decision"]["overall_classification"], STATUS_CLEAN)
        self.assertTrue((out_clean / "report.json").exists())
        self.assertTrue((out_clean / "report.html").exists())
        # Verify JSON is valid
        parsed = json.loads((out_clean / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(parsed["decision"]["overall_classification"], STATUS_CLEAN)

        out_cm = self.tmp_dir / "rep_cm"
        rep_cm = pipe.analyze(cm_p, output_dir=out_cm)
        self.assertEqual(rep_cm["decision"]["overall_classification"], STATUS_SUSPICIOUS)
        self.assertGreater(len(rep_cm["evidence_files"]), 0)
        for ev in rep_cm["evidence_files"]:
            self.assertTrue(Path(ev["image_path"]).exists())
        self.assertTrue((out_cm / "temporal_diagnostics.png").exists())


if __name__ == "__main__":
    unittest.main()

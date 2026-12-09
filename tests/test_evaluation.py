"""Unit tests for the evaluation module (metrics, splitting, runner)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from evaluation import (
    assert_no_source_leakage,
    check_technical_properties,
    compute_classification_metrics,
    run_evaluation,
    split_by_source_video,
    tune_threshold_on_validation,
)
from reporting import PipelineConfig, VideoForensicsPipeline
from tests.test_reporting import _make_video


class TestEvaluationModule(unittest.TestCase):
    def test_metrics_and_threshold_tuning(self) -> None:
        y_true = [0, 0, 0, 1, 1, 1]
        y_pred = [0, 0, 1, 0, 1, 1]
        scores = [0.1, 0.2, 0.6, 0.4, 0.8, 0.9]

        m = compute_classification_metrics(y_true, y_pred, scores)
        self.assertEqual(m["confusion_matrix"], {"tn": 2, "fp": 1, "fn": 1, "tp": 2})
        self.assertAlmostEqual(m["precision"], 2 / 3, places=3)
        self.assertAlmostEqual(m["recall"], 2 / 3, places=3)
        self.assertAlmostEqual(m["fpr"], 1 / 3, places=3)
        self.assertIsNotNone(m["roc_auc"])

        thr, _ = tune_threshold_on_validation(y_true, scores, min_precision=0.8)
        self.assertGreater(thr, 0.5)

    def test_source_video_splitting_prevents_leakage(self) -> None:
        rows = []
        for s in range(10):
            rows.append({"video_id": f"orig_{s}", "source_video_id": f"src_{s}", "label": 0})
            rows.append({"video_id": f"fake_{s}", "source_video_id": f"src_{s}", "label": 1})
        df = pd.DataFrame(rows)
        split_df = split_by_source_video(df, seed=7)
        assert_no_source_leakage(split_df)

        # Confirm intentional leakage is caught
        leaked = split_df.copy()
        leaked.loc[leaked["video_id"] == "fake_0", "split"] = (
            "val" if leaked.loc[leaked["video_id"] == "orig_0", "split"].iloc[0] != "val" else "train"
        )
        with self.assertRaises(AssertionError):
            assert_no_source_leakage(leaked)

    def test_evaluation_runner_on_synthetic_manifest(self) -> None:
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
                        "dataset": "synthetic_smoke",
                        "manipulation_category": "copy_move",
                        "is_synthetic": True,
                    },
                    {
                        "path": str(cm_p),
                        "label": 1,
                        "dataset": "synthetic_smoke",
                        "manipulation_category": "copy_move",
                        "is_synthetic": True,
                    },
                ]
            )
            props = check_technical_properties(manifest)
            self.assertTrue(props["valid"].all())

            pipe = VideoForensicsPipeline(
                PipelineConfig(sample_every_sec=0.25, max_sampled_frames=10, save_visualizations=False)
            )
            per_video, summary = run_evaluation(manifest, pipeline=pipe)
            self.assertEqual(len(per_video), 2)
            self.assertEqual(len(summary), 1)
            self.assertTrue(bool(summary.iloc[0]["is_synthetic"]))
            self.assertEqual(summary.iloc[0]["tp"], 1)
            self.assertEqual(summary.iloc[0]["tn"], 1)


if __name__ == "__main__":
    unittest.main()

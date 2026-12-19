"""Unit tests for the calibrated classical AI/face manipulation detector."""

from __future__ import annotations

from pathlib import Path
import re
import tempfile
import unittest

import cv2
import numpy as np

from detection import (
    STATUS_CLEAN,
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    detect_ai_face_manipulation,
    load_face_manipulation_config,
)


def _write_video(path: Path, frames: list[np.ndarray], fps: float = 20.0) -> None:
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened(), f"Could not create test video {path}"
    for f in frames:
        vw.write(f)
    vw.release()


def _make_blank_video(path: Path, n_frames: int = 30, fps: float = 20.0) -> None:
    frames = [np.full((240, 320, 3), 120 + (i % 20), dtype=np.uint8) for i in range(n_frames)]
    _write_video(path, frames, fps=fps)


def _make_synthetic_face_video(
    path: Path,
    n_frames: int = 30,
    fps: float = 20.0,
    blur_inner_face: bool = True,
) -> None:
    """Create a frontal oval-head video with clean surround and optional blurred face core."""
    frames = []
    for i in range(n_frames):
        img = np.full((240, 320, 3), 230, dtype=np.uint8)
        cx = 160 + (i % 3) - 1
        cy = 120
        # High-contrast oval head + paired dark eyes + mouth
        cv2.ellipse(img, (cx, cy), (50, 65), 0, 0, 360, (175, 195, 220), -1)
        if blur_inner_face:
            roi = img[cy - 40 : cy + 40, cx - 32 : cx + 32]
            img[cy - 40 : cy + 40, cx - 32 : cx + 32] = cv2.GaussianBlur(roi, (15, 15), 5.0)
        cv2.ellipse(img, (cx, cy), (50, 65), 0, 0, 360, (40, 40, 40), 2)
        cv2.circle(img, (cx - 20, cy - 18), 7, (30, 30, 30), -1)
        cv2.circle(img, (cx + 20, cy - 18), 7, (30, 30, 30), -1)
        cv2.ellipse(img, (cx, cy + 32), (16, 6), 0, 0, 180, (30, 30, 30), 2)
        frames.append(img)
    _write_video(path, frames, fps=fps)


class TestAIFaceManipulation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_config_loads_automatically_and_has_onnx_spec(self) -> None:
        cfg, path = load_face_manipulation_config()
        self.assertTrue(path.exists())
        self.assertEqual(path.name, "face_manipulation_config.json")
        self.assertTrue(cfg["deep_learning_used"])
        self.assertIn("onnx_model", cfg)
        self.assertIn("robust_normalization_dev", cfg)
        self.assertIn("feature_weights", cfg)
        self.assertIn("decision_thresholds", cfg)
        self.assertAlmostEqual(cfg["decision_thresholds"]["low_threshold"], 0.2611, places=4)
        self.assertAlmostEqual(cfg["decision_thresholds"]["high_threshold"], 0.6523, places=4)
        self.assertIn("regularization", cfg)
        self.assertIn("two_branch_weights", cfg)
        self.assertEqual(cfg["regularization"]["min_agreeing_cues"], 2)

        with self.assertRaises(FileNotFoundError):
            load_face_manipulation_config(self.tmp_dir / "nonexistent.json")

    def test_no_heavy_dl_runtime_imports_in_module(self) -> None:
        mod_path = Path(__file__).resolve().parent.parent / "detection" / "ai_face_manipulation.py"
        src = mod_path.read_text(encoding="utf-8")
        # Inference runs via cv2.dnn ONNX so no PyTorch/TF/Keras runtime is needed locally
        banned = ["tensorflow", "torch", "keras", "transformers", "timm", "mediapipe"]
        for pkg in banned:
            self.assertIsNone(
                re.search(rf"(?:^|\b)(import\s+{pkg}|from\s+{pkg})", src),
                f"Unexpected heavy DL runtime import '{pkg}' found in ai_face_manipulation.py",
            )

    def test_missing_empty_and_corrupted_files_handled_gracefully(self) -> None:
        # Missing file
        res_missing = detect_ai_face_manipulation(self.tmp_dir / "missing.mp4")
        self.assertEqual(res_missing["verdict"], STATUS_INCONCLUSIVE)
        self.assertTrue(res_missing["error"])
        self.assertIsNone(res_missing["uncalibrated_composite_score"])

        # Empty file
        empty_p = self.tmp_dir / "empty.mp4"
        empty_p.write_bytes(b"")
        res_empty = detect_ai_face_manipulation(empty_p)
        self.assertEqual(res_empty["verdict"], STATUS_INCONCLUSIVE)
        self.assertTrue(res_empty["error"])

        # Corrupted file
        corrupt_p = self.tmp_dir / "corrupt.mp4"
        corrupt_p.write_bytes(b"not a valid video file" * 40)
        res_corrupt = detect_ai_face_manipulation(corrupt_p)
        self.assertEqual(res_corrupt["verdict"], STATUS_INCONCLUSIVE)
        self.assertTrue(res_corrupt["error"])

    def test_no_detected_faces_returns_inconclusive(self) -> None:
        blank_p = self.tmp_dir / "no_face.mp4"
        _make_blank_video(blank_p, n_frames=30, fps=20.0)
        res = detect_ai_face_manipulation(blank_p)
        self.assertEqual(res["verdict"], STATUS_INCONCLUSIVE)
        self.assertEqual(res["features"]["valid_face_pairs"], 0)
        self.assertEqual(res["suspicious_frames"], [])
        self.assertEqual(res["error"], "")
        self.assertGreater(len(res["limitations"]), 0)

    def test_output_schema_and_timestamps_on_synthetic_face_video(self) -> None:
        fps = 20.0
        face_p = self.tmp_dir / "synthetic_face.mp4"
        _make_synthetic_face_video(face_p, n_frames=30, fps=fps, blur_inner_face=True)

        res = detect_ai_face_manipulation(face_p)
        # Validate top-level schema
        for key in (
            "verdict",
            "method",
            "uncalibrated_composite_score",
            "score_note",
            "reason",
            "features",
            "thresholds",
            "suspicious_frames",
            "limitations",
            "config_path",
            "error",
        ):
            self.assertIn(key, res)

        self.assertIn(res["verdict"], {STATUS_SUSPICIOUS, STATUS_CLEAN, STATUS_INCONCLUSIVE})
        self.assertEqual(res["method"], "efficientnet_b0_onnx_face_manipulation")
        self.assertEqual(res["error"], "")
        self.assertGreaterEqual(res["features"]["valid_face_pairs"], 3)
        self.assertIsNotNone(res["uncalibrated_composite_score"])

        # Verify all calibrated features are populated
        for fkey in (
            "lap_var_ratio_mean",
            "noise_log_ratio_mean",
            "log_fft_high_ratio_mean",
            "log_fft_high_ratio_std",
            "fft_ring_diff_mean",
            "lu_lap_log_mean",
            "face_flow_jitter_std",
        ):
            self.assertIsNotNone(res["features"][fkey], f"Missing feature {fkey}")

        # Verify timestamps and bounding boxes on any surfaced suspicious frames
        for sf in res["suspicious_frames"]:
            expected_ts = round(sf["frame_index"] / fps, 4)
            self.assertAlmostEqual(sf["timestamp_sec"], expected_ts, places=3)
            self.assertEqual(len(sf["bbox"]), 4)
            x, y, w, h = sf["bbox"]
            self.assertGreater(w, 0)
            self.assertGreater(h, 0)

    def test_regularization_clips_outliers_and_counts_agreeing_cues(self) -> None:
        from detection.ai_face_manipulation import _score_and_agreement_from_features

        cfg, _ = load_face_manipulation_config()
        # 1) Smoothing-suppression branch (Deepfakes/NeuralTextures-like profile)
        smooth_profile = {
            "lap_var_ratio_mean": 0.30,
            "noise_log_ratio_mean": -0.60,
            "log_fft_high_ratio_mean": 0.47,
            "log_fft_high_ratio_std": 0.003,
            "fft_ring_diff_mean": -0.02,
            "lu_lap_log_mean": -0.20,
            "face_flow_jitter_std": 0.50,
        }
        s1, a1, br1 = _score_and_agreement_from_features(smooth_profile, cfg)
        self.assertIsNotNone(s1)
        self.assertEqual(br1, "smoothing_suppression")
        self.assertGreaterEqual(a1, 2)

        # 2) Sharpening/reenactment branch (FaceSwap/Face2Face-like profile)
        sharp_profile = {
            "lap_var_ratio_mean": 1.60,
            "noise_log_ratio_mean": 0.40,
            "log_fft_high_ratio_mean": 0.53,
            "log_fft_high_ratio_std": 0.009,
            "fft_ring_diff_mean": 0.02,
            "lu_lap_log_mean": 0.65,
            "face_flow_jitter_std": 0.50,
        }
        s2, a2, br2 = _score_and_agreement_from_features(sharp_profile, cfg)
        self.assertIsNotNone(s2)
        self.assertEqual(br2, "sharpening_reenactment")
        self.assertGreaterEqual(a2, 2)
        self.assertGreater(s2, cfg["decision_thresholds"]["high_threshold"])

        # 3) Single-feature outlier is clipped and has < 2 agreeing cues
        single_cue = {
            "lap_var_ratio_mean": 0.773,
            "noise_log_ratio_mean": -0.01426,
            "log_fft_high_ratio_mean": 0.10,   # extreme outlier -> clipped to +2.5
            "log_fft_high_ratio_std": 0.00642,
            "fft_ring_diff_mean": -0.01323,
            "lu_lap_log_mean": -0.11842,
            "face_flow_jitter_std": 0.48555,
        }
        s3, a3, _ = _score_and_agreement_from_features(single_cue, cfg)
        self.assertIsNotNone(s3)
        self.assertEqual(a3, 1)
        self.assertLessEqual(s3, 2.5 * 0.40 + 1e-4)


if __name__ == "__main__":
    unittest.main()

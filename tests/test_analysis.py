"""Unit tests for the classical analysis module."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from analysis import (
    ClassicalFaceAnalyzer,
    block_texture_inconsistency,
    compute_dense_optical_flow,
    compute_fft_magnitude,
    compute_lbp_map,
    extract_noise_residual,
    flow_motion_series,
    frequency_statistics,
    noise_inconsistency_score,
    texture_summary,
)


class TestAnalysisModule(unittest.TestCase):
    def test_noise_analysis_detects_higher_noise_patch(self) -> None:
        rng = np.random.RandomState(42)
        base = np.full((256, 256, 3), 128, dtype=np.uint8)
        clean = np.clip(base + rng.normal(0, 2.0, base.shape), 0, 255).astype(np.uint8)

        spliced = clean.copy()
        spliced[64:160, 64:160] = np.clip(
            128 + rng.normal(0, 25.0, (96, 96, 3)), 0, 255
        ).astype(np.uint8)

        m_clean, hm_clean = noise_inconsistency_score(clean, block_size=32)
        m_splice, hm_splice = noise_inconsistency_score(spliced, block_size=32)

        self.assertEqual(hm_clean.shape, (256, 256))
        self.assertEqual(hm_splice.shape, (256, 256))
        self.assertGreater(m_splice["noise_max_z"], m_clean["noise_max_z"])
        self.assertGreater(m_splice["noise_outlier_fraction"], m_clean["noise_outlier_fraction"])

    def test_frequency_analysis_distinguishes_blur(self) -> None:
        rng = np.random.RandomState(7)
        sharp = rng.randint(0, 255, (160, 160, 3), dtype=np.uint8)
        blurred = cv2.GaussianBlur(sharp, (9, 9), 3.0)

        mag = compute_fft_magnitude(sharp)
        self.assertEqual(mag.shape, (160, 160))

        s_sharp = frequency_statistics(sharp)
        s_blur = frequency_statistics(blurred)
        self.assertGreater(s_sharp["fft_high_energy"], s_blur["fft_high_energy"])

    def test_texture_analysis_and_lbp(self) -> None:
        rng = np.random.RandomState(1)
        img = rng.randint(0, 255, (192, 192, 3), dtype=np.uint8)
        lbp = compute_lbp_map(img)
        self.assertEqual(lbp.shape, (192, 192))

        summary = texture_summary(img)
        self.assertGreater(summary["lbp_entropy"], 0.0)
        self.assertGreater(summary["laplacian_variance"], 0.0)

        metrics, hm = block_texture_inconsistency(img, block_size=48)
        self.assertEqual(hm.shape, (192, 192))
        self.assertIn("texture_max_z", metrics)

    def test_optical_flow_tracks_translation(self) -> None:
        rng = np.random.RandomState(3)
        canvas = cv2.GaussianBlur(
            rng.randint(0, 255, (200, 300, 3)).astype(np.uint8), (0, 0), 1.5
        )
        f0 = canvas[:, 0:200]
        f1 = canvas[:, 4:204]  # shifted left by 4 px
        f2 = canvas[:, 8:208]

        stats = compute_dense_optical_flow(f0, f1, resize_width=200)
        self.assertGreater(stats["flow_mean_mag"], 1.0)
        self.assertLess(stats["flow_mean_vx"], -1.0)

        series = flow_motion_series([f0, f1, f2], resize_width=200)
        self.assertEqual(len(series), 2)

    def test_classical_face_analyzer_handles_no_face(self) -> None:
        analyzer = ClassicalFaceAnalyzer()
        blank = np.full((240, 320, 3), 120, dtype=np.uint8)
        res = analyzer.analyze_frame(blank)
        self.assertFalse(res.face_detected)
        self.assertIsNone(res.bbox)

    def test_noise_residual_shape(self) -> None:
        img = np.zeros((100, 120, 3), dtype=np.uint8)
        res = extract_noise_residual(img)
        self.assertEqual(res.shape, (100, 120))


if __name__ == "__main__":
    unittest.main()

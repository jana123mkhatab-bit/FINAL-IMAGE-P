"""Unit tests for the video_processing module."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from video_detection.models import (
    ExtractionConfig,
    compute_color_histogram,
    extract_around_indices,
    extract_frames,
    extract_metadata,
    resize_preserve_aspect,
    to_grayscale,
    to_hsv,
    to_lab,
    to_rgb,
    to_ycrcb,
    validate_video,
)


def _create_synthetic_video(
    path: Path,
    n_frames: int = 30,
    fps: float = 15.0,
    size: tuple[int, int] = (320, 240),
    fourcc: str = "mp4v",
) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    w, h = size
    for idx in range(n_frames):
        frame = np.full((h, w, 3), (idx * 5) % 255, dtype=np.uint8)
        cv2.putText(
            frame,
            f"F{idx}",
            (20, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )
        writer.write(frame)
    writer.release()


class TestVideoProcessing(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.valid_mp4 = self.tmp_dir / "sample.mp4"
        _create_synthetic_video(self.valid_mp4, n_frames=30, fps=15.0, size=(320, 240))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_validate_valid_video(self) -> None:
        res = validate_video(self.valid_mp4)
        self.assertTrue(res.is_valid, res.error)
        self.assertEqual(res.extension, ".mp4")
        self.assertGreater(res.file_size_bytes, 0)

    def test_validate_invalid_cases(self) -> None:
        # Missing file
        missing = validate_video(self.tmp_dir / "missing.mp4")
        self.assertFalse(missing.is_valid)
        self.assertIn("does not exist", missing.error.lower())

        # Empty file
        empty = self.tmp_dir / "empty.mp4"
        empty.write_bytes(b"")
        res_empty = validate_video(empty)
        self.assertFalse(res_empty.is_valid)
        self.assertIn("empty", res_empty.error.lower())

        # Unsupported extension
        txt = self.tmp_dir / "notes.txt"
        txt.write_text("not a video")
        res_txt = validate_video(txt)
        self.assertFalse(res_txt.is_valid)
        self.assertIn("unsupported", res_txt.error.lower())

        # Corrupted file
        corrupt = self.tmp_dir / "corrupt.mp4"
        corrupt.write_bytes(b"not valid mp4 bytes" * 50)
        res_corrupt = validate_video(corrupt)
        self.assertFalse(res_corrupt.is_valid)

    def test_metadata_extraction(self) -> None:
        meta = extract_metadata(self.valid_mp4)
        self.assertEqual(meta.width, 320)
        self.assertEqual(meta.height, 240)
        self.assertAlmostEqual(meta.fps, 15.0, places=1)
        self.assertEqual(meta.frame_count, 30)
        self.assertAlmostEqual(meta.duration_sec, 2.0, places=1)
        self.assertGreater(meta.bitrate_kbps, 0.0)

    def test_frame_extraction_and_timestamps(self) -> None:
        out_dir = self.tmp_dir / "frames"
        cfg = ExtractionConfig(sample_every_sec=0.5, max_frames=10, save_dir=out_dir)
        records = extract_frames(self.valid_mp4, config=cfg)
        self.assertGreater(len(records), 0)
        self.assertLessEqual(len(records), 10)
        for rec in records:
            self.assertIsNotNone(rec.image)
            self.assertAlmostEqual(rec.timestamp_sec, rec.frame_index / 15.0, places=3)
            self.assertTrue(Path(rec.saved_path).exists())

    def test_targeted_extraction(self) -> None:
        records = extract_around_indices(self.valid_mp4, center_indices=[10], radius=2)
        indices = [r.frame_index for r in records]
        self.assertEqual(indices, [8, 9, 10, 11, 12])

    def test_preprocessing_utilities(self) -> None:
        img = np.random.RandomState(0).randint(0, 255, (240, 320, 3), dtype=np.uint8)
        same = resize_preserve_aspect(img, max_dim=None)
        self.assertEqual(same.shape, img.shape)

        scaled = resize_preserve_aspect(img, max_dim=160)
        self.assertEqual(scaled.shape[:2], (120, 160))

        lb = resize_preserve_aspect(img, target_size=(200, 200), letterbox=True)
        self.assertEqual(lb.shape, (200, 200, 3))

        self.assertEqual(to_grayscale(img).ndim, 2)
        self.assertEqual(to_rgb(img).shape, img.shape)
        self.assertEqual(to_ycrcb(img).shape, img.shape)
        self.assertEqual(to_hsv(img).shape, img.shape)
        self.assertEqual(to_lab(img).shape, img.shape)

        hist = compute_color_histogram(img, bins=16, color_space="hsv")
        self.assertEqual(hist.shape, (48,))
        self.assertAlmostEqual(float(hist.sum()), 3.0, places=4)


if __name__ == "__main__":
    unittest.main()

"""Unit tests verifying bias-mitigation guards for classical copy-move detection."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from video_detection.models import (
    STATUS_INCONCLUSIVE,
    FrameRecord,
    analyze_copy_move,
    detect_copy_move_in_frame,
)


class TestBiasMitigation(unittest.TestCase):
    def test_periodic_texture_does_not_trigger_copy_move(self) -> None:
        # Global repeating brick/tile-like pattern spanning the entire frame
        tile = np.zeros((32, 32, 3), dtype=np.uint8)
        cv2.rectangle(tile, (2, 2), (28, 28), (180, 180, 180), 2)
        cv2.line(tile, (4, 16), (26, 16), (255, 255, 255), 1)
        cv2.circle(tile, (16, 10), 4, (220, 220, 220), -1)
        grid = np.tile(tile, (8, 10, 1))
        res = detect_copy_move_in_frame(grid, min_inliers=8)
        self.assertFalse(res["flagged"])

    def test_smooth_frames_return_inconclusive(self) -> None:
        # Smooth textureless frames (<30 keypoints) -> copy-move returns Inconclusive
        smooth_recs = [
            FrameRecord(i, i * 0.5, np.full((240, 320, 3), 120 + i, dtype=np.uint8))
            for i in range(4)
        ]
        self.assertEqual(analyze_copy_move(smooth_recs).status, STATUS_INCONCLUSIVE)


if __name__ == "__main__":
    unittest.main()

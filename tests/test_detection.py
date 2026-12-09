"""Unit tests for all classical detectors in the detection module."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from detection import (
    STATUS_CLEAN,
    STATUS_INCONCLUSIVE,
    STATUS_SUSPICIOUS,
    analyze_ai_face_manipulation,
    analyze_copy_move,
    analyze_frame_manipulation,
    analyze_splicing,
    analyze_temporal_consistency,
)
from video_processing import ExtractionConfig, FrameRecord, extract_frames


def _make_textured_frames(n: int = 60, size: tuple[int, int] = (320, 240), seed: int = 0) -> list[np.ndarray]:
    rng = np.random.RandomState(seed)
    w, h = size
    bg = cv2.GaussianBlur(
        rng.randint(0, 255, (h * 2, w * 2, 3)).astype(np.uint8), (0, 0), 1.2
    )
    bg = cv2.normalize(bg, None, 0, 255, cv2.NORM_MINMAX)
    frames = []
    for t in range(n):
        x = int(t * 2) % (w - 1)
        y = int(t * 1) % (h - 1)
        f = bg[y : y + h, x : x + w].copy()
        cv2.circle(f, (40 + (3 * t) % (w - 80), 120), 18, (0, 200, 255), -1)
        frames.append(f)
    return frames


def _write_frames(path: Path, frames: list[np.ndarray], fps: float = 20.0) -> None:
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


class TestDetectors(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.base_frames = _make_textured_frames(n=60, size=(320, 240), seed=11)
        self.clean_video = self.tmp_dir / "clean.mp4"
        _write_frames(self.clean_video, self.base_frames, fps=20.0)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_copy_move_clean_vs_region_and_segment(self) -> None:
        # Clean
        clean_recs = extract_frames(self.clean_video, ExtractionConfig(frame_step=10, max_frames=6))
        res_clean = analyze_copy_move(clean_recs, video_path=self.clean_video, fps=20.0)
        self.assertEqual(res_clean.status, STATUS_CLEAN)

        # Within-frame region copy-move
        cm_frames = [f.copy() for f in self.base_frames]
        for f in cm_frames:
            f[130:210, 180:280] = f[20:100, 20:120].copy()
        cm_recs = [
            FrameRecord(frame_index=i, timestamp_sec=i / 20.0, image=cm_frames[i])
            for i in range(0, 30, 5)
        ]
        res_region = analyze_copy_move(cm_recs, feature_type="sift", min_inliers=8)
        self.assertEqual(res_region.status, STATUS_SUSPICIOUS)
        self.assertGreaterEqual(res_region.metrics["within_frame_hits"], 2)
        self.assertTrue(res_region.findings[0].localization_supported)
        self.assertIsNotNone(res_region.findings[0].mask)

        # Cross-frame repeated segment
        seg_frames = [f.copy() for f in self.base_frames]
        seg_frames[35:47] = [f.copy() for f in seg_frames[5:17]]
        seg_video = self.tmp_dir / "repeated_seg.mp4"
        _write_frames(seg_video, seg_frames, fps=20.0)
        res_seg = analyze_copy_move(clean_recs[:3], video_path=seg_video, fps=20.0)
        self.assertEqual(res_seg.status, STATUS_SUSPICIOUS)
        self.assertGreaterEqual(res_seg.metrics["repeated_segments_count"], 1)

    def test_splicing_clean_vs_spliced(self) -> None:
        rng = np.random.RandomState(5)
        clean_recs = []
        spliced_recs = []
        for i in range(5):
            base = np.full((256, 256, 3), 120 + i * 2, dtype=np.uint8)
            clean = np.clip(base + rng.normal(0, 2.0, base.shape), 0, 255).astype(np.uint8)
            spliced = clean.copy()
            spliced[64:160, 64:160] = np.clip(
                130 + rng.normal(0, 28.0, (96, 96, 3)), 0, 255
            ).astype(np.uint8)
            clean_recs.append(FrameRecord(frame_index=i, timestamp_sec=i * 0.5, image=clean))
            spliced_recs.append(FrameRecord(frame_index=i, timestamp_sec=i * 0.5, image=spliced))

        res_clean = analyze_splicing(clean_recs)
        res_spliced = analyze_splicing(spliced_recs)
        self.assertEqual(res_clean.status, STATUS_CLEAN)
        self.assertEqual(res_spliced.status, STATUS_SUSPICIOUS)
        self.assertIsNotNone(res_spliced.findings[0].heatmap)

    def test_frame_manipulation_clean_vs_dup_and_jump(self) -> None:
        res_clean = analyze_frame_manipulation(self.clean_video, fps=20.0)
        self.assertEqual(res_clean.status, STATUS_CLEAN)

        # Inject a duplicated frame at index 15 and an inverted-frame splice jump at index 35
        tampered = [f.copy() for f in self.base_frames]
        tampered[15] = tampered[14].copy()
        tampered[35] = 255 - tampered[35]
        tampered_path = self.tmp_dir / "tampered_temporal.mp4"
        _write_frames(tampered_path, tampered, fps=20.0)

        res_tamp = analyze_frame_manipulation(tampered_path, fps=20.0)
        self.assertEqual(res_tamp.status, STATUS_SUSPICIOUS)
        self.assertGreaterEqual(res_tamp.metrics["duplicate_frames_count"], 1)
        self.assertGreaterEqual(res_tamp.metrics["jump_events_count"], 1)

    def test_temporal_optical_flow(self) -> None:
        clean_recs = [
            FrameRecord(frame_index=i, timestamp_sec=i / 20.0, image=self.base_frames[i])
            for i in range(15)
        ]
        res_clean = analyze_temporal_consistency(clean_recs)
        self.assertEqual(res_clean.status, STATUS_CLEAN)

        # Inject 2 distinct scene jumps (frames 4 and 10) -> >=2 anomalies => Potentially manipulated
        jumped = [f.copy() for f in self.base_frames[:15]]
        jumped[4] = np.flipud(np.fliplr(jumped[4]))
        jumped[10] = np.flipud(np.fliplr(jumped[10]))
        jump_recs = [
            FrameRecord(frame_index=i, timestamp_sec=i / 20.0, image=jumped[i])
            for i in range(15)
        ]
        res_jump = analyze_temporal_consistency(jump_recs)
        self.assertEqual(res_jump.status, STATUS_SUSPICIOUS)

        # Single isolated motion spike (e.g. abrupt cut without return) should downgrade to Inconclusive
        cut = [f.copy() for f in self.base_frames[:15]]
        for k in range(7, 15):
            cut[k] = np.flipud(np.fliplr(cut[k]))
        cut_recs = [
            FrameRecord(frame_index=i, timestamp_sec=i / 20.0, image=cut[i])
            for i in range(15)
        ]
        res_cut = analyze_temporal_consistency(cut_recs)
        self.assertEqual(res_cut.status, STATUS_INCONCLUSIVE)

    def test_ai_face_inconclusive_without_faces(self) -> None:
        recs = [
            FrameRecord(frame_index=i, timestamp_sec=i * 0.5, image=self.base_frames[i])
            for i in range(5)
        ]
        res = analyze_ai_face_manipulation(recs)
        self.assertEqual(res.status, STATUS_INCONCLUSIVE)


if __name__ == "__main__":
    unittest.main()

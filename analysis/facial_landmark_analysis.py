"""Classical facial localization, geometry, and blending-boundary analysis.

Strictly traditional computer vision (no neural networks, no YuNet/MTCNN/RetinaFace/MediaPipe).
- Uses OpenCV Haar cascades when available (OpenCV 4.x).
- On OpenCV 5.x (where CascadeClassifier was removed), uses a skin-color-agnostic,
  luminance-only classical detector (CLAHE grayscale + bilateral symmetry + vertical
  oval edge/gradient profile + upper-region paired eye-contrast check) to avoid
  skin-tone and lighting-color bias.

Known limitation: Classical face/eye localization degrades on profile views,
occlusions, and extreme lighting. Frames without reliable detections are marked
as undetected rather than guessed, yielding 'Inconclusive' when coverage is low.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .frequency_analysis import frequency_statistics
from .noise_analysis import extract_noise_residual
from .texture_analysis import texture_summary


@dataclass
class FaceFrameMetrics:
    """Handcrafted visual and geometric measurements for a single detected face."""

    face_detected: bool
    detector_backend: str = "none"
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    eyes_detected: int = 0
    eye_distance_ratio: Optional[float] = None
    eye_tilt_deg: Optional[float] = None
    color_boundary_z: float = 0.0
    noise_boundary_ratio: float = 1.0
    sharpness_boundary_ratio: float = 1.0
    face_laplacian_var: float = 0.0
    face_fft_high_ratio: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class ClassicalFaceAnalyzer:
    """Skin-color-agnostic classical face/eye localizer and boundary analyzer."""

    def __init__(self, min_face_px: int = 48) -> None:
        self.min_face_px = min_face_px
        self.face_cascade = None
        self.eye_cascade = None
        self.backend = "classical_luminance_symmetry"
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        if hasattr(cv2, "CascadeClassifier"):
            local_xml = (
                Path(__file__).resolve().parent.parent
                / "models"
                / "haarcascade_frontalface_default.xml"
            )
            face_candidates: List[Path] = []
            if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                face_candidates.append(
                    Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
                )
            if local_xml.exists():
                face_candidates.append(local_xml)
            for cand in face_candidates:
                if cand.exists():
                    fc = cv2.CascadeClassifier(str(cand))
                    if not fc.empty():
                        self.face_cascade = fc
                        self.backend = "opencv_haar_cascade"
                        break
            if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                ec = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_eye.xml"
                )
                if not ec.empty():
                    self.eye_cascade = ec

    def _detect_face_luminance_fallback(
        self, bgr: np.ndarray
    ) -> Optional[Tuple[int, int, int, int]]:
        """Color-invariant classical head/face candidate detector using luminance & symmetry.

        Uses CLAHE-normalized grayscale edges, oval contour geometry, left-right
        intensity symmetry, and upper-face paired eye-contrast verification.
        Never thresholds on skin hue/chroma.
        """
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        norm_gray = self._clahe.apply(gray)
        h, w = norm_gray.shape[:2]
        min_side = max(self.min_face_px, min(h, w) // 8)

        blurred = cv2.GaussianBlur(norm_gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_bbox: Optional[Tuple[int, int, int, int]] = None
        best_score = 0.0

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < min_side or bh < min_side or bw > int(0.85 * w) or bh > int(0.9 * h):
                continue
            aspect = bw / max(float(bh), 1.0)
            if not (0.60 <= aspect <= 1.25):
                continue

            roi = norm_gray[y : y + bh, x : x + bw]
            # Check bilateral left-right symmetry (frontal faces are roughly symmetric)
            flipped = cv2.flip(roi, 1)
            r_f = roi.astype(np.float32)
            f_f = flipped.astype(np.float32)
            std_r = float(r_f.std())
            if std_r < 12.0:
                continue
            corr = float(
                np.mean((r_f - r_f.mean()) * (f_f - f_f.mean())) / (std_r * float(f_f.std()) + 1e-6)
            )
            if corr < 0.45:
                continue

            # Verify paired dark eye-region contrast in upper-middle band
            eyes = self._detect_eyes_classical(roi)
            if len(eyes) < 2:
                continue

            score = corr * float(bw * bh)
            if score > best_score:
                best_score = score
                best_bbox = (int(x), int(y), int(bw), int(bh))

        return best_bbox

    def _detect_eyes_classical(
        self, face_gray: np.ndarray
    ) -> List[Tuple[float, float]]:
        """Locate eye centers in the upper face region via Haar or dark-blob symmetry."""
        fh, fw = face_gray.shape[:2]
        upper = face_gray[: max(1, int(0.6 * fh)), :]

        if self.eye_cascade is not None:
            eyes = self.eye_cascade.detectMultiScale(
                upper,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(max(10, fw // 12), max(10, fh // 12)),
            )
            if len(eyes) >= 2:
                top2 = sorted(eyes, key=lambda e: int(e[2]) * int(e[3]), reverse=True)[:2]
                return sorted(
                    [(e[0] + e[2] / 2.0, e[1] + e[3] / 2.0) for e in top2],
                    key=lambda p: p[0],
                )
            return []

        y0, y1 = int(0.2 * fh), max(int(0.52 * fh), int(0.2 * fh) + 2)
        band = face_gray[y0:y1, :]
        if band.size == 0 or fw < 20:
            return []
        blur = cv2.GaussianBlur(band, (5, 5), 0)
        mid = fw // 2
        lx0, lx1 = max(1, int(0.15 * fw)), max(2, mid - int(0.06 * fw))
        rx0, rx1 = min(fw - 2, mid + int(0.06 * fw)), min(fw, int(0.85 * fw))
        left_half = blur[:, lx0:lx1]
        right_half = blur[:, rx0:rx1]
        if left_half.size == 0 or right_half.size == 0:
            return []

        band_med = float(np.median(blur))
        band_std = float(blur.std())
        if band_std < 10.0:
            return []

        ly, lx = np.unravel_index(int(np.argmin(left_half)), left_half.shape)
        ry, rx = np.unravel_index(int(np.argmin(right_half)), right_half.shape)

        # Both eye minima must be meaningfully darker than the surrounding band and roughly level
        l_dark = (band_med - float(left_half[ly, lx])) / (band_std + 1e-4)
        r_dark = (band_med - float(right_half[ry, rx])) / (band_std + 1e-4)
        y_diff_ratio = abs(float(ly) - float(ry)) / max(float(fh), 1.0)
        if l_dark < 1.2 or r_dark < 1.2 or y_diff_ratio > 0.12:
            return []

        return [
            (float(lx + lx0), float(ly + y0)),
            (float(rx + rx0), float(ry + y0)),
        ]

    def detect_primary_face(self, bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        if self.face_cascade is not None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
            norm_gray = self._clahe.apply(gray)
            min_side = max(self.min_face_px, min(norm_gray.shape[:2]) // 10)
            faces = self.face_cascade.detectMultiScale(
                norm_gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(min_side, min_side),
            )
            if len(faces) == 0:
                return None
            x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
            return int(x), int(y), int(w), int(h)

        return self._detect_face_luminance_fallback(bgr)

    def analyze_frame(self, bgr: np.ndarray) -> FaceFrameMetrics:
        bbox = self.detect_primary_face(bgr)
        if bbox is None:
            return FaceFrameMetrics(face_detected=False, detector_backend=self.backend)

        x, y, w, h = bbox
        H, W = bgr.shape[:2]
        face_roi = bgr[y : y + h, x : x + w]
        face_gray = self._clahe.apply(cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY))

        eye_centers = self._detect_eyes_classical(face_gray)
        eye_distance_ratio = None
        eye_tilt_deg = None
        if len(eye_centers) >= 2:
            dx = eye_centers[1][0] - eye_centers[0][0]
            dy = eye_centers[1][1] - eye_centers[0][1]
            dist = float(np.hypot(dx, dy))
            eye_distance_ratio = round(dist / max(float(w), 1.0), 4)
            eye_tilt_deg = round(float(np.degrees(np.arctan2(dy, max(dx, 1e-6)))), 3)

        # Blending-boundary ring around the face vs. inner face core
        margin = max(8, int(0.2 * max(w, h)))
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(W, x + w + margin), min(H, y + h + margin)
        outer_roi = bgr[y0:y1, x0:x1]

        ring_mask = np.ones(outer_roi.shape[:2], dtype=bool)
        iy0, iy1 = y - y0, y - y0 + h
        ix0, ix1 = x - x0, x - x0 + w
        ring_mask[iy0:iy1, ix0:ix1] = False

        cx0, cx1 = int(0.2 * w), max(int(0.8 * w), int(0.2 * w) + 1)
        cy0, cy1 = int(0.2 * h), max(int(0.8 * h), int(0.2 * h) + 1)
        inner_core = face_roi[cy0:cy1, cx0:cx1]

        color_boundary_z = 0.0
        noise_ratio = 1.0
        sharp_ratio = 1.0

        if np.any(ring_mask) and inner_core.size > 0:
            # Illumination-invariant chroma comparison (a*, b* normalized by ring spread)
            lab_outer = cv2.cvtColor(outer_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab_inner = cv2.cvtColor(inner_core, cv2.COLOR_BGR2LAB).astype(np.float32)
            ring_ab = lab_outer[ring_mask][:, 1:3]
            inner_ab = lab_inner.reshape(-1, 3)[:, 1:3]
            ring_std = np.maximum(ring_ab.std(axis=0), 4.0)
            color_boundary_z = float(np.linalg.norm((inner_ab.mean(axis=0) - ring_ab.mean(axis=0)) / ring_std))

            res_outer = extract_noise_residual(outer_roi)
            res_inner = extract_noise_residual(inner_core)
            ring_vals = res_outer[ring_mask]
            ring_sigma = float(np.median(np.abs(ring_vals - np.median(ring_vals)))) * 1.4826 + 0.25
            inner_sigma = float(np.median(np.abs(res_inner - np.median(res_inner)))) * 1.4826 + 0.25
            noise_ratio = float(inner_sigma / ring_sigma)

            lap_outer = np.abs(cv2.Laplacian(cv2.cvtColor(outer_roi, cv2.COLOR_BGR2GRAY), cv2.CV_32F))
            lap_inner = np.abs(cv2.Laplacian(cv2.cvtColor(inner_core, cv2.COLOR_BGR2GRAY), cv2.CV_32F))
            sharp_ratio = float((lap_inner.mean() + 0.5) / (lap_outer[ring_mask].mean() + 0.5))

        tex = texture_summary(face_roi)
        freq = frequency_statistics(face_roi)

        return FaceFrameMetrics(
            face_detected=True,
            detector_backend=self.backend,
            bbox=bbox,
            eyes_detected=len(eye_centers),
            eye_distance_ratio=eye_distance_ratio,
            eye_tilt_deg=eye_tilt_deg,
            color_boundary_z=round(color_boundary_z, 4),
            noise_boundary_ratio=round(noise_ratio, 4),
            sharpness_boundary_ratio=round(sharp_ratio, 4),
            face_laplacian_var=tex["laplacian_variance"],
            face_fft_high_ratio=freq["fft_high_to_total_ratio"],
        )

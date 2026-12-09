"""2D Fourier Transform (FFT) magnitude-spectrum analysis."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def compute_fft_magnitude(image: np.ndarray) -> np.ndarray:
    """Compute the centered 2D FFT log-magnitude spectrum of a frame."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray_f = gray.astype(np.float32)

    # Apply a 2D Hann window to reduce border spectral leakage
    h, w = gray_f.shape
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    windowed = gray_f * np.outer(wy, wx)

    fft = np.fft.fft2(windowed)
    fft_shift = np.fft.fftshift(fft)
    mag = np.log1p(np.abs(fft_shift)).astype(np.float32)
    return mag


def radial_frequency_profile(
    magnitude: np.ndarray,
    n_bins: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the azimuthally averaged 1D radial profile of a 2D FFT spectrum."""
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = float(np.hypot(cy, cx)) + 1e-6
    norm_r = dist / max_r

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    profile = np.zeros(n_bins, dtype=np.float32)
    for i in range(n_bins):
        mask = (norm_r >= edges[i]) & (norm_r < edges[i + 1])
        if np.any(mask):
            profile[i] = float(magnitude[mask].mean())
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, profile


def frequency_statistics(image: np.ndarray) -> Dict[str, float]:
    """Extract handcrafted frequency-domain summary features from a frame."""
    mag = compute_fft_magnitude(image)
    centers, profile = radial_frequency_profile(mag, n_bins=32)

    low_energy = float(profile[:6].mean())
    mid_energy = float(profile[6:18].mean())
    high_energy = float(profile[18:].mean())
    total = low_energy + mid_energy + high_energy + 1e-6

    # Spectral slope (linear fit of radial profile vs normalized radius)
    slope = float(np.polyfit(centers[2:], profile[2:], 1)[0]) if len(profile) > 3 else 0.0

    # High-frequency peakiness (can indicate upsampling/resampling or grid artifacts)
    high_std = float(profile[18:].std())
    high_peak_ratio = float(profile[18:].max() / (high_energy + 1e-6))

    return {
        "fft_low_energy": round(low_energy, 4),
        "fft_mid_energy": round(mid_energy, 4),
        "fft_high_energy": round(high_energy, 4),
        "fft_high_to_total_ratio": round(high_energy / total, 4),
        "fft_radial_slope": round(slope, 4),
        "fft_high_std": round(high_std, 4),
        "fft_high_peak_ratio": round(high_peak_ratio, 4),
    }

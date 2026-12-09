"""Noise-residual extraction and spatial noise-inconsistency analysis."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def extract_noise_residual(
    image: np.ndarray,
    method: str = "median",
    ksize: int = 3,
) -> np.ndarray:
    """Extract a high-pass noise residual from a BGR or grayscale frame.

    Uses classical median or Gaussian denoising subtraction (no neural denoisers).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray_f = gray.astype(np.float32)

    if method == "gaussian":
        denoised = cv2.GaussianBlur(gray_f, (ksize | 1, ksize | 1), 0)
    else:
        denoised = cv2.medianBlur(gray, ksize | 1).astype(np.float32)

    return gray_f - denoised


def block_noise_variance_map(
    residual: np.ndarray,
    block_size: int = 32,
) -> np.ndarray:
    """Compute a 2D grid of local robust noise standard-deviation estimates.

    Uses Median Absolute Deviation (MAD) per block so strong edges do not
    completely dominate the local noise estimate.
    """
    h, w = residual.shape[:2]
    bh = max(1, h // block_size)
    bw = max(1, w // block_size)
    cropped = residual[: bh * block_size, : bw * block_size]
    blocks = cropped.reshape(bh, block_size, bw, block_size).transpose(0, 2, 1, 3)
    flat = blocks.reshape(bh, bw, -1)
    med = np.median(flat, axis=2, keepdims=True)
    mad = np.median(np.abs(flat - med), axis=2)
    sigma_map = 1.4826 * mad
    return sigma_map.astype(np.float32)


def noise_inconsistency_score(
    image: np.ndarray,
    block_size: int = 32,
    z_threshold: float = 3.0,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Measure spatial noise-level inconsistency across a frame.

    Returns (metrics_dict, anomaly_zscore_map). Spliced regions from another
    camera or compression history often exhibit elevated or suppressed local
    noise variance compared with the surrounding frame.
    """
    residual = extract_noise_residual(image)
    sigma_map = block_noise_variance_map(residual, block_size=block_size)

    # Floor MAD relative to median noise to avoid false-positive z-score blowup
    # on uniformly compressed macroblocks.
    vals = sigma_map.ravel()
    med_sigma = float(np.median(vals))
    raw_mad = float(np.median(np.abs(vals - med_sigma))) * 1.4826
    mad_sigma = max(raw_mad, 0.15 * med_sigma, 0.35)

    z_map = np.abs(sigma_map - med_sigma) / mad_sigma
    outlier_mask = z_map > z_threshold
    outlier_fraction = float(outlier_mask.mean()) if z_map.size else 0.0
    max_z = float(z_map.max()) if z_map.size else 0.0
    p95_z = float(np.percentile(z_map, 95)) if z_map.size else 0.0

    # Upsample z_map to frame dimensions for visualization overlays
    h, w = image.shape[:2]
    heatmap = cv2.resize(z_map.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)

    metrics = {
        "median_noise_sigma": round(med_sigma, 4),
        "noise_mad": round(mad_sigma, 4),
        "noise_outlier_fraction": round(outlier_fraction, 4),
        "noise_p95_z": round(p95_z, 4),
        "noise_max_z": round(max_z, 4),
    }
    return metrics, heatmap

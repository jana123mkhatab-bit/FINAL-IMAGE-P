"""Classical texture and edge-consistency analysis (LBP, gradients, sharpness)."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def compute_lbp_map(image: np.ndarray) -> np.ndarray:
    """Compute an 8-neighbor classical Local Binary Pattern (LBP) map using NumPy."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return np.zeros_like(gray, dtype=np.uint8)

    center = gray[1:-1, 1:-1]
    offsets = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
    ]
    lbp = np.zeros_like(center, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        y0, y1 = 1 + dy, gray.shape[0] - 1 + dy
        x0, x1 = 1 + dx, gray.shape[1] - 1 + dx
        lbp |= ((gray[y0:y1, x0:x1] >= center).astype(np.uint8) << bit)

    out = np.zeros_like(gray, dtype=np.uint8)
    out[1:-1, 1:-1] = lbp
    return out


def texture_summary(image: np.ndarray) -> Dict[str, float]:
    """Compute global classical texture, sharpness, and edge features."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    lbp = compute_lbp_map(gray)
    hist, _ = np.histogram(lbp.ravel(), bins=32, range=(0, 256))
    probs = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
    nz = probs[probs > 0]
    lbp_entropy = float(-(nz * np.log2(nz)).sum())

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap.var())

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    edges = cv2.Canny(gray, 50, 150)

    return {
        "lbp_entropy": round(lbp_entropy, 4),
        "laplacian_variance": round(lap_var, 4),
        "mean_gradient_mag": round(float(grad_mag.mean()), 4),
        "edge_density": round(float((edges > 0).mean()), 4),
    }


def block_texture_inconsistency(
    image: np.ndarray,
    block_size: int = 48,
    z_threshold: float = 3.0,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compare local block-wise sharpness and LBP entropy to detect texture anomalies."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    bh = max(1, h // block_size)
    bw = max(1, w // block_size)

    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    lbp = compute_lbp_map(gray)

    sharp_grid = np.zeros((bh, bw), dtype=np.float32)
    ent_grid = np.zeros((bh, bw), dtype=np.float32)

    for r in range(bh):
        for c in range(bw):
            y0, y1 = r * block_size, (r + 1) * block_size
            x0, x1 = c * block_size, (c + 1) * block_size
            sharp_grid[r, c] = float(lap[y0:y1, x0:x1].mean())
            hist, _ = np.histogram(lbp[y0:y1, x0:x1].ravel(), bins=16, range=(0, 256))
            p = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
            nz = p[p > 0]
            ent_grid[r, c] = float(-(nz * np.log2(nz)).sum())

    def _zmap(grid: np.ndarray) -> np.ndarray:
        med = float(np.median(grid))
        mad = float(np.median(np.abs(grid - med))) * 1.4826 + 1e-4
        return np.abs(grid - med) / mad

    z_combined = 0.5 * (_zmap(sharp_grid) + _zmap(ent_grid))
    heatmap = cv2.resize(z_combined.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)

    metrics = {
        "texture_outlier_fraction": round(float((z_combined > z_threshold).mean()), 4),
        "texture_p95_z": round(float(np.percentile(z_combined, 95)), 4),
        "texture_max_z": round(float(z_combined.max()), 4),
    }
    return metrics, heatmap

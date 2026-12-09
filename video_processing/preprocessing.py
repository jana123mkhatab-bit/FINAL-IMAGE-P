"""Forensic-safe frame preprocessing utilities (OpenCV + NumPy only)."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def resize_preserve_aspect(
    image: np.ndarray,
    max_dim: Optional[int] = None,
    target_size: Optional[Tuple[int, int]] = None,
    letterbox: bool = False,
) -> np.ndarray:
    """Resize a frame while preserving aspect ratio.

    Leave max_dim and target_size as None when full-resolution forensic
    signals (e.g., noise residuals or fine compression cues) must be preserved.
    """
    h, w = image.shape[:2]
    if target_size is not None:
        tw, th = target_size
        if not letterbox:
            interp = cv2.INTER_AREA if (tw < w or th < h) else cv2.INTER_LINEAR
            return cv2.resize(image, (tw, th), interpolation=interp)
        scale = min(tw / w, th / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (nw, nh), interpolation=interp)
        channels = image.shape[2] if image.ndim == 3 else 1
        canvas = (
            np.zeros((th, tw, channels), dtype=image.dtype)
            if image.ndim == 3
            else np.zeros((th, tw), dtype=image.dtype)
        )
        y0, x0 = (th - nh) // 2, (tw - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        return canvas

    if max_dim is None or max(h, w) <= max_dim:
        return image.copy()

    scale = max_dim / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)


def to_grayscale(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def to_rgb(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_ycrcb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)


def to_hsv(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)


def compute_color_histogram(
    bgr: np.ndarray,
    bins: int = 32,
    color_space: str = "hsv",
) -> np.ndarray:
    """Compute a normalized concatenated per-channel color histogram."""
    if color_space == "hsv":
        img = to_hsv(bgr)
        ranges = [(0, 180), (0, 256), (0, 256)]
    elif color_space == "ycrcb":
        img = to_ycrcb(bgr)
        ranges = [(0, 256), (0, 256), (0, 256)]
    else:
        img = bgr
        ranges = [(0, 256), (0, 256), (0, 256)]

    hists = []
    for ch, rng in enumerate(ranges):
        h = cv2.calcHist([img], [ch], None, [bins], list(rng)).ravel().astype(np.float32)
        total = float(h.sum())
        if total > 0:
            h /= total
        hists.append(h)
    return np.concatenate(hists)

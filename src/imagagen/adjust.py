"""Colour adjustment (brightness / contrast / saturation / temperature).

The Adjust dialog previews its effect client-side with the exact same math
(canvas.js ``applyAdjust``), so the pipeline order and the constants below are
shared with the frontend and not negotiable. Everything runs on 8-bit sRGB
values (no linearisation):

    temperature gains -> brightness -> contrast (pivot 128) -> saturation
"""

from __future__ import annotations

import numpy as np

# Rec. 601 luma weights (same as the frontend preview)
LUMA = (0.299, 0.587, 0.114)


def temperature_gains(t: float) -> tuple[float, float, float]:
    """Colour-temperature channel gains; ``t`` in -100..100, positive = warm."""
    w = t / 100.0
    return (1.0 + 0.28 * w, 1.0 - 0.05 * w, 1.0 - 0.28 * w)


def adjust_array(arr: np.ndarray, brightness: float = 1.0, contrast: float = 1.0,
                 saturation: float = 1.0, temperature: float = 0.0) -> np.ndarray:
    """RGB uint8 ``(H,W,3)`` -> adjusted copy.

    Neutral parameters (1, 1, 1, 0) return a pixel-identical image; results are
    rounded and clamped to 0..255. The input array is never modified.
    """
    a = arr.astype(np.float32)
    gr, gg, gb = temperature_gains(temperature)
    a[..., 0] *= gr
    a[..., 1] *= gg
    a[..., 2] *= gb
    if brightness != 1.0:
        a *= brightness
    if contrast != 1.0:
        a = (a - 128.0) * contrast + 128.0
    if saturation != 1.0:
        lum = a[..., 0] * LUMA[0] + a[..., 1] * LUMA[1] + a[..., 2] * LUMA[2]
        a = lum[..., None] + (a - lum[..., None]) * saturation
    return np.clip(np.round(a), 0.0, 255.0).astype(np.uint8)

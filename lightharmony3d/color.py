"""
Color space conversion utilities (IEC 61966-2-1 sRGB).

Used by the renderer and by the shadow composite for linear-space operations.
"""

import numpy as np


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """Convert sRGB [0,1] to linear light [0,1]."""
    x = np.clip(x, 0.0, 1.0)
    return np.where(
        x <= 0.04045,
        x / 12.92,
        np.power((x + 0.055) / 1.055, 2.4),
    )


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """Convert linear light [0,1] to sRGB [0,1]."""
    x = np.clip(x, 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(x, 1.0 / 2.4) - 0.055,
    )

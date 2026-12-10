"""
Image I/O helpers.

Handles RGBA/RGB reading (BGR -> RGB channel reorder) and RGB saving via OpenCV.
Used by the renderer and the composition pipeline.
"""

import numpy as np
import cv2


def read_image_rgba(path: str) -> np.ndarray:
    """
    Read an image as float32 RGBA in [0,1] with RGB channel order.

    Args:
        path: Path to image file.

    Returns:
        np.ndarray: [H, W, 4] float32 RGBA array.
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    # img: [H, W, C] uint8 BGR(A)
    img = img.astype(np.float32) / 255.0
    if img.ndim == 2:
        img = np.stack([img] * 3 + [np.ones_like(img)], axis=-1)
    if img.shape[2] == 3:
        rgba = np.concatenate(
            [img[..., ::-1], np.ones(img.shape[:2] + (1,), dtype=np.float32)],
            axis=-1,
        )
    elif img.shape[2] == 4:
        rgba = img[..., [2, 1, 0, 3]]  # BGR(A) -> RGB(A)
    else:
        raise ValueError(f"Unsupported channel count: {img.shape[2]}")
    return rgba


def read_image_rgb(path: str) -> np.ndarray:
    """
    Read an image as float32 RGB in [0,1] with RGB channel order.

    Args:
        path: Path to image file.

    Returns:
        np.ndarray: [H, W, 3] float32 RGB array.
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    img = img.astype(np.float32) / 255.0
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = img[..., :3]
    rgb = img[..., ::-1]  # BGR -> RGB
    return rgb


def save_rgb(path: str, rgb: np.ndarray) -> None:
    """Save a float32 RGB [0,1] image as uint8 PNG via OpenCV."""
    arr = (rgb * 255.0).clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(path), arr[..., ::-1])  # RGB -> BGR

"""Privacy blurring and coordinate fallback utilities (Issue #66 / W12-3)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def compute_bumper_fallback_box(
    vehicle_bbox_xyxy: np.ndarray | Sequence[float],
    bottom_ratio: float = 0.35,
) -> np.ndarray:
    """Compute fallback bounding box covering the vehicle lower bumper zone.

    Args:
        vehicle_bbox_xyxy: Vehicle bounding box [x1, y1, x2, y2].
        bottom_ratio: Proportion of vehicle height from the bottom (default: 0.35).

    Returns:
        Bounding box [bx1, by1, bx2, by2] covering center 80% width and lower bumper band.
    """
    x1, y1, x2, y2 = (
        float(vehicle_bbox_xyxy[0]),
        float(vehicle_bbox_xyxy[1]),
        float(vehicle_bbox_xyxy[2]),
        float(vehicle_bbox_xyxy[3]),
    )
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    ratio = float(np.clip(bottom_ratio, 0.05, 0.95))

    bx1 = x1 + 0.10 * w
    by1 = y2 - ratio * h
    bx2 = x2 - 0.10 * w
    by2 = y2
    return np.array([bx1, by1, bx2, by2], dtype=np.float32)


def blur_plates(
    frame: np.ndarray,
    boxes_xyxy: np.ndarray | Sequence[Sequence[float]] | Sequence[float],
    blur_strength: int = 31,
    copy: bool = True,
) -> np.ndarray:
    """Apply Gaussian Blur to specified bounding box regions for privacy protection.

    Args:
        frame: Source image frame (H, W, 3) or (H, W) uint8.
        boxes_xyxy: List or array of boxes in [x1, y1, x2, y2] format.
        blur_strength: Kernel size for Gaussian blur. Forced to odd int >= 3.
        copy: If True, operates on a copy; if False, modifies in-place.

    Returns:
        Frame with blurred regions.

    Raises:
        ValueError: If frame is None, empty, or has invalid dimensions.
    """
    if frame is None or frame.size == 0 or frame.ndim not in (2, 3):
        raise ValueError("Invalid frame array")

    k = int(blur_strength)
    if k < 3:
        k = 3
    if k % 2 == 0:
        k += 1

    out = frame.copy() if copy else frame
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return out

    boxes_arr = np.asarray(boxes_xyxy, dtype=np.float32)
    if boxes_arr.ndim == 1:
        if len(boxes_arr) < 4:
            return out
        boxes_arr = boxes_arr.reshape((1, -1))

    h, w = out.shape[:2]

    for b in boxes_arr:
        if len(b) < 4:
            continue
        x1, y1, x2, y2 = b[:4]
        ix1 = int(np.clip(np.floor(x1), 0, w))
        iy1 = int(np.clip(np.floor(y1), 0, h))
        ix2 = int(np.clip(np.ceil(x2), 0, w))
        iy2 = int(np.clip(np.ceil(y2), 0, h))

        if ix2 <= ix1 or iy2 <= iy1:
            continue

        roi = out[iy1:iy2, ix1:ix2]
        out[iy1:iy2, ix1:ix2] = cv2.GaussianBlur(roi, (k, k), 0)

    return out

"""Core geometry and bounding box utility functions.

Includes format conversions, letterbox inverse scaling, vectorized IoU computation,
and class-aware Non-Maximum Suppression (NMS).
"""

from __future__ import annotations

import numpy as np


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """Convert bounding boxes from [x1, y1, x2, y2] to [x_min, y_min, width, height].

    Args:
        boxes: Array of shape (N, 4) or (4,) with coordinates [x1, y1, x2, y2].

    Returns:
        Array of the same shape with [x_min, y_min, width, height].
    """
    x1, y1, x2, y2 = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    w = x2 - x1
    h = y2 - y1
    return np.stack([x1, y1, w, h], axis=-1)


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert bounding boxes from [x_min, y_min, width, height] to [x1, y1, x2, y2].

    Args:
        boxes: Array of shape (N, 4) or (4,) with coordinates [x_min, y_min, width, height].

    Returns:
        Array of the same shape with [x1, y1, x2, y2].
    """
    x, y, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    x2 = x + w
    y2 = y + h
    return np.stack([x, y, x2, y2], axis=-1)


def xyxy_to_cxcywh(boxes: np.ndarray) -> np.ndarray:
    """Convert bounding boxes from [x1, y1, x2, y2] to [x_center, y_center, width, height].

    Args:
        boxes: Array of shape (N, 4) or (4,) with coordinates [x1, y1, x2, y2].

    Returns:
        Array of the same shape with [x_center, y_center, width, height].
    """
    x1, y1, x2, y2 = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    return np.stack([cx, cy, w, h], axis=-1)


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert bounding boxes from [x_center, y_center, width, height] to [x1, y1, x2, y2].

    Args:
        boxes: Array of shape (N, 4) or (4,) with coordinates [x_center, y_center, width, height].

    Returns:
        Array of the same shape with [x1, y1, x2, y2].
    """
    cx, cy, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return np.stack([x1, y1, x2, y2], axis=-1)


def scale_boxes(
    boxes: np.ndarray,
    current_shape: tuple[int, int],
    original_shape: tuple[int, int],
    ratio_pad: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> np.ndarray:
    """Rescale boxes from letterbox-padded shape back to original image shape.

    Handles removing padding offsets (pad_w, pad_h), scaling by gain, and
    clipping coordinates to original image bounds [0, width] and [0, height].

    Args:
        boxes: Array of shape (N, 4) in [x1, y1, x2, y2] format.
        current_shape: (height, width) of the letterboxed image input (e.g. 640, 640).
        original_shape: (height, width) of the raw image (e.g. 1080, 1920).
        ratio_pad: Optional precalculated ((gain_w, gain_h), (pad_w, pad_h)).
            If None, gain and pad are computed assuming uniform scaling with centered padding.

    Returns:
        Array of shape (N, 4) in [x1, y1, x2, y2] scaled and clipped to original_shape.
    """
    if len(boxes) == 0:
        return boxes.copy()

    orig_h, orig_w = original_shape
    curr_h, curr_w = current_shape

    if ratio_pad is None:
        gain = min(curr_h / orig_h, curr_w / orig_w)
        pad_w = (curr_w - orig_w * gain) / 2.0
        pad_h = (curr_h - orig_h * gain) / 2.0
    else:
        gain = ratio_pad[0][0]
        pad_w, pad_h = ratio_pad[1]

    scaled = boxes.copy().astype(np.float32)
    scaled[..., [0, 2]] -= pad_w
    scaled[..., [1, 3]] -= pad_h
    scaled[..., :4] /= gain

    # Clip coordinates to original boundaries
    scaled[..., [0, 2]] = np.clip(scaled[..., [0, 2]], 0.0, float(orig_w))
    scaled[..., [1, 3]] = np.clip(scaled[..., [1, 3]], 0.0, float(orig_h))

    return scaled


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise Intersection over Union (IoU) between two sets of boxes.

    Vectorized implementation using NumPy broadcasting.

    Args:
        boxes_a: Array of shape (N, 4) in [x1, y1, x2, y2] format.
        boxes_b: Array of shape (M, 4) in [x1, y1, x2, y2] format.

    Returns:
        IoU matrix of shape (N, M) with values in range [0.0, 1.0].
        If N == 0 or M == 0, returns an empty array of shape (N, M).
    """
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    # Intersection coordinates
    inter_x1 = np.maximum(boxes_a[:, 0, None], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, 1, None], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, 2, None], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, 3, None], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # Areas of individual boxes
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )

    union_area = area_a[:, None] + area_b[None, :] - inter_area
    return np.where(union_area > 0.0, inter_area / union_area, 0.0).astype(np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Perform Non-Maximum Suppression (NMS) on bounding boxes.

    Args:
        boxes: Array of shape (N, 4) in [x1, y1, x2, y2] format.
        scores: Array of shape (N,) with confidence scores.
        iou_thr: IoU threshold for suppressing overlapping boxes (0.0 to 1.0).

    Returns:
        Array of kept box indices of dtype int64, sorted in descending order of score.
        If N == 0, returns an empty int64 array of shape (0,).
    """
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)

    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []

    while len(order) > 0:
        top_idx = int(order[0])
        keep.append(top_idx)

        if len(order) == 1:
            break

        # Compute IoU between top box and remaining boxes
        top_box = boxes[top_idx : top_idx + 1]
        remaining_boxes = boxes[order[1:]]
        ious = iou_matrix(top_box, remaining_boxes)[0]

        # Suppress boxes with iou > iou_thr
        valid_mask = ious <= iou_thr
        order = order[1:][valid_mask]

    return np.array(keep, dtype=np.int64)


def batched_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_thr: float,
) -> np.ndarray:
    """Perform class-aware Non-Maximum Suppression across multiple classes.

    Uses coordinate offset trick: offsets boxes of different classes so they
    never overlap, then applies single-class NMS.

    Args:
        boxes: Array of shape (N, 4) in [x1, y1, x2, y2] format.
        scores: Array of shape (N,) with confidence scores.
        class_ids: Array of shape (N,) with integer class IDs.
        iou_thr: IoU threshold for suppressing overlapping boxes within the same class.

    Returns:
        Array of kept box indices of dtype int64, sorted in descending order of score.
    """
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)

    max_coord = float(boxes.max()) if len(boxes) > 0 else 0.0
    offsets = class_ids.astype(np.float32) * (max_coord + 1.0)
    offset_boxes = boxes.copy().astype(np.float32)
    offset_boxes[:, 0] += offsets
    offset_boxes[:, 1] += offsets
    offset_boxes[:, 2] += offsets
    offset_boxes[:, 3] += offsets

    return nms(offset_boxes, scores, iou_thr)

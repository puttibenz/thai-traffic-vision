"""Data association module between detector boxes and tracker states (Issue #17 / W05-2, W06-1).

Computes IoU cost matrix with optional class-aware gating and score fusion, and solves optimal
bipartite matching via Hungarian algorithm (scipy.optimize.linear_sum_assignment).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.core.geometry import iou_matrix


def iou_cost_matrix(
    det_boxes: np.ndarray,
    trk_boxes: np.ndarray,
    det_classes: np.ndarray | None = None,
    trk_classes: np.ndarray | None = None,
    class_aware: bool = True,
    det_scores: np.ndarray | None = None,
    fuse_score: bool = False,
    precomputed_ious: np.ndarray | None = None,
) -> np.ndarray:
    """Compute pairwise cost matrix C = 1.0 - IoU between detections and trackers.

    Args:
        det_boxes: Array of shape (D, 4) in [x1, y1, x2, y2] format.
        trk_boxes: Array of shape (T, 4) in [x1, y1, x2, y2] format.
        det_classes: Optional array of shape (D,) with detection class IDs.
        trk_classes: Optional array of shape (T,) with tracker class IDs.
        class_aware: If True, sets cost to a large penalty (1e6) when classes mismatch.
        det_scores: Optional array of shape (D,) with detection confidence scores.
        fuse_score: If True, scales IoU by detection score: cost = 1.0 - (IoU * det_scores).
        precomputed_ious: Optional precomputed pairwise IoU matrix of shape (D, T).

    Returns:
        Cost matrix of shape (D, T) with values in [0.0, 1.0] (or 1e6 for class mismatch).
    """
    d_boxes = np.asarray(det_boxes, dtype=np.float32).reshape(-1, 4)
    t_boxes = np.asarray(trk_boxes, dtype=np.float32).reshape(-1, 4)

    num_dets = len(d_boxes)
    num_trks = len(t_boxes)

    if num_dets == 0 or num_trks == 0:
        return np.zeros((num_dets, num_trks), dtype=np.float32)

    # Compute or reuse pairwise IoU (D, T)
    if precomputed_ious is not None:
        ious = np.asarray(precomputed_ious, dtype=np.float32).copy()
    else:
        ious = iou_matrix(d_boxes, t_boxes)

    # Score fusion (used in ByteTrack Stage 1)
    if fuse_score and det_scores is not None:
        scores = np.asarray(det_scores, dtype=np.float32).reshape(-1, 1)
        if len(scores) == num_dets:
            ious = ious * scores

    cost = 1.0 - ious

    # Class-aware penalty
    if class_aware and det_classes is not None and trk_classes is not None:
        d_cls = np.asarray(det_classes, dtype=np.int64).flatten()
        t_cls = np.asarray(trk_classes, dtype=np.int64).flatten()
        if len(d_cls) == num_dets and len(t_cls) == num_trks:
            mismatch_mask = d_cls[:, None] != t_cls[None, :]
            cost[mismatch_mask] = 1e6

    return cost.astype(np.float32)


def associate_detections_to_trackers(
    det_boxes: np.ndarray,
    trk_boxes: np.ndarray,
    iou_threshold: float = 0.3,
    det_classes: np.ndarray | None = None,
    trk_classes: np.ndarray | None = None,
    class_aware: bool = True,
    det_scores: np.ndarray | None = None,
    fuse_score: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Associate detections to tracked objects using IoU cost matrix and Hungarian matching.

    Args:
        det_boxes: Array of shape (D, 4) in [x1, y1, x2, y2] format.
        trk_boxes: Array of shape (T, 4) in [x1, y1, x2, y2] format.
        iou_threshold: Minimum IoU required for a valid match.
        det_classes: Optional array of shape (D,) of class IDs for detections.
        trk_classes: Optional array of shape (T,) of class IDs for trackers.
        class_aware: If True, disallows matches between different object classes.
        det_scores: Optional array of shape (D,) with detection confidence scores.
        fuse_score: If True, uses score-fused IoU cost matrix for Hungarian matching.

    Returns:
        matches: Array of shape (M, 2) of (det_idx, trk_idx) pairs.
        unmatched_detections: Array of shape (U_D,) of unmatched detection indices.
        unmatched_trackers: Array of shape (U_T,) of unmatched tracker indices.
    """
    d_boxes = np.asarray(det_boxes, dtype=np.float32).reshape(-1, 4)
    t_boxes = np.asarray(trk_boxes, dtype=np.float32).reshape(-1, 4)

    num_dets = len(d_boxes)
    num_trks = len(t_boxes)

    # Edge cases: no detections or no active trackers
    if num_dets == 0:
        return (
            np.empty((0, 2), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.arange(num_trks, dtype=np.int64),
        )
    if num_trks == 0:
        return (
            np.empty((0, 2), dtype=np.int64),
            np.arange(num_dets, dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    # Compute raw pairwise IoU for geometric gating
    raw_ious = iou_matrix(d_boxes, t_boxes)

    cost_matrix = iou_cost_matrix(
        det_boxes=d_boxes,
        trk_boxes=t_boxes,
        det_classes=det_classes,
        trk_classes=trk_classes,
        class_aware=class_aware,
        det_scores=det_scores,
        fuse_score=fuse_score,
        precomputed_ious=raw_ious,
    )

    # Solve optimal bipartite matching via Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches: list[tuple[int, int]] = []
    unmatched_dets = set(range(num_dets))
    unmatched_trks = set(range(num_trks))

    for r, c in zip(row_ind, col_ind, strict=False):
        c_cost = cost_matrix[r, c]
        # Valid match if not penalized by class and geometric IoU >= threshold
        if c_cost < 1e5 and raw_ious[r, c] >= (iou_threshold - 1e-5):
            matches.append((int(r), int(c)))
            unmatched_dets.discard(int(r))
            unmatched_trks.discard(int(c))

    matches_arr = np.array(matches, dtype=np.int64) if matches else np.empty((0, 2), dtype=np.int64)
    unmatched_dets_arr = np.array(sorted(unmatched_dets), dtype=np.int64)
    unmatched_trks_arr = np.array(sorted(unmatched_trks), dtype=np.int64)

    return matches_arr, unmatched_dets_arr, unmatched_trks_arr

"""Object detection evaluation metrics: PR curves, AP, and mAP.

COCO-compliant 101-point interpolated Average Precision evaluator.
"""

from __future__ import annotations

import numpy as np

from src.core.geometry import iou_matrix


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute Average Precision using 101-point interpolation (COCO standard).

    Evaluates precision at 101 recall points evenly spaced from 0.0 to 1.0.
    For each recall threshold r, the precision is interpolated as the maximum
    precision observed for any recall r' >= r.

    Args:
        recalls: 1D array of recall values.
        precisions: 1D array of corresponding precision values.

    Returns:
        Average Precision (AP) as a float in [0.0, 1.0]. Returns 0.0 if empty.
    """
    if len(recalls) == 0 or len(precisions) == 0:
        return 0.0

    r_points = np.linspace(0.0, 1.0, 101)
    p_interp = []

    for r in r_points:
        valid_prec = precisions[recalls >= r]
        p_interp.append(float(np.max(valid_prec)) if len(valid_prec) > 0 else 0.0)

    return float(np.mean(p_interp))


def match_detections_single_image(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_thr: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Match predicted boxes to ground truth boxes for a single class in one image.

    Each ground truth box can be matched to at most one prediction (greedy matching
    on highest IoU >= iou_thr in descending order of score).

    Args:
        pred_boxes: Array of shape (P, 4) in [x1, y1, x2, y2] format.
        pred_scores: Array of shape (P,) confidence scores.
        gt_boxes: Array of shape (G, 4) in [x1, y1, x2, y2] format.
        iou_thr: IoU threshold for a valid match.

    Returns:
        tp: Binary array of shape (P,) where 1.0 indicates a True Positive.
        fp: Binary array of shape (P,) where 1.0 indicates a False Positive.
    """
    num_preds = len(pred_boxes)
    tp = np.zeros(num_preds, dtype=np.float32)
    fp = np.zeros(num_preds, dtype=np.float32)

    if num_preds == 0:
        return tp, fp

    if len(gt_boxes) == 0:
        fp[:] = 1.0
        return tp, fp

    # Process in descending order of score
    order = np.argsort(-pred_scores, kind="stable")
    ious = iou_matrix(pred_boxes[order], gt_boxes)

    matched_gt: set[int] = set()

    for rank, orig_idx in enumerate(order):
        best_gt_idx = int(np.argmax(ious[rank]))
        best_iou = float(ious[rank, best_gt_idx])

        if best_iou >= iou_thr and best_gt_idx not in matched_gt:
            tp[orig_idx] = 1.0
            matched_gt.add(best_gt_idx)
        else:
            fp[orig_idx] = 1.0

    return tp, fp


def compute_pr_curve(
    tp: np.ndarray,
    fp: np.ndarray,
    num_gt: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cumulative Precision and Recall curves from TP and FP vectors.

    Args:
        tp: Array of shape (N,) indicating whether the i-th prediction is TP.
        fp: Array of shape (N,) indicating whether the i-th prediction is FP.
        num_gt: Total number of ground truth instances for this class across all images.

    Returns:
        recalls: Array of shape (N,) with cumulative recall values.
        precisions: Array of shape (N,) with cumulative precision values.
        If num_gt == 0 or N == 0, returns empty arrays.
    """
    if num_gt == 0 or len(tp) == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recalls = (tp_cum / float(num_gt)).astype(np.float32)
    precisions = (tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)).astype(np.float32)

    return recalls, precisions


def evaluate_class_ap(
    pred_boxes_all: np.ndarray,
    pred_scores_all: np.ndarray,
    pred_img_indices: np.ndarray,
    gt_boxes_per_img: dict[int, np.ndarray] | dict[str, np.ndarray],
    num_total_gt: int,
    iou_thresholds: list[float] | None = None,
) -> dict[str, float]:
    """Evaluate AP@50, AP@75, and AP@[.5:.95] for a single class across an entire dataset.

    Args:
        pred_boxes_all: Array of shape (P, 4) in [x1, y1, x2, y2] format.
        pred_scores_all: Array of shape (P,) confidence scores.
        pred_img_indices: Array of shape (P,) with integer image IDs (int64) for each prediction.
        gt_boxes_per_img: Dict mapping image ID to ground truth boxes (G_i, 4).
        num_total_gt: Total count of ground truth instances across all images.
        iou_thresholds: List of IoU thresholds. Default: [0.50, 0.55, ..., 0.95].

    Returns:
        Dictionary containing 'ap50', 'ap75', 'ap50_95', 'precision50', 'recall50', 'num_gt'.
    """
    if iou_thresholds is None:
        iou_thresholds = [round(x, 2) for x in np.linspace(0.50, 0.95, 10)]

    if num_total_gt == 0 or len(pred_scores_all) == 0:
        return {
            "ap50": 0.0,
            "ap75": 0.0,
            "ap50_95": 0.0,
            "precision50": 0.0,
            "recall50": 0.0,
            "num_gt": float(num_total_gt),
        }

    # Sort all predictions globally by descending confidence
    sort_order = np.argsort(-pred_scores_all, kind="stable")
    sorted_boxes = pred_boxes_all[sort_order]
    sorted_img_ids = pred_img_indices[sort_order]

    num_preds = len(sorted_boxes)
    ap_list: list[float] = []
    p50, r50 = 0.0, 0.0

    for iou_thr in iou_thresholds:
        tp = np.zeros(num_preds, dtype=np.float32)
        fp = np.zeros(num_preds, dtype=np.float32)

        matched_gt: dict[int | str, set[int]] = {img_id: set() for img_id in gt_boxes_per_img}

        for i in range(num_preds):
            img_id = sorted_img_ids[i]
            img_gts = gt_boxes_per_img.get(img_id, np.zeros((0, 4), dtype=np.float32))

            if len(img_gts) == 0:
                fp[i] = 1.0
                continue

            ious = iou_matrix(sorted_boxes[i : i + 1], img_gts)[0]
            best_gt_idx = int(np.argmax(ious))
            best_iou = float(ious[best_gt_idx])

            if best_iou >= iou_thr and best_gt_idx not in matched_gt[img_id]:
                tp[i] = 1.0
                matched_gt[img_id].add(best_gt_idx)
            else:
                fp[i] = 1.0

        recalls, precisions = compute_pr_curve(tp, fp, num_total_gt)
        ap = compute_ap(recalls, precisions)
        ap_list.append(ap)

        if abs(iou_thr - 0.50) < 1e-4:
            r50 = float(recalls[-1]) if len(recalls) > 0 else 0.0
            p50 = float(precisions[-1]) if len(precisions) > 0 else 0.0

    # Locate AP@75
    idx75 = min(5, len(ap_list) - 1)
    for idx, thr in enumerate(iou_thresholds):
        if abs(thr - 0.75) < 1e-4:
            idx75 = idx
            break

    return {
        "ap50": float(ap_list[0]),
        "ap75": float(ap_list[idx75]),
        "ap50_95": float(np.mean(ap_list)),
        "precision50": p50,
        "recall50": r50,
        "num_gt": float(num_total_gt),
    }


def compute_map(
    class_metrics: dict[str, dict[str, float]],
    classes_to_include: list[str] | None = None,
    ignore_empty_gt: bool = False,
) -> tuple[float, float]:
    """Compute overall mean AP across classes.

    Args:
        class_metrics: Dict mapping class_name -> {'ap50': float, 'ap50_95': float, ...}.
        classes_to_include: Optional list of class names to include in the average.
            If None, all classes in class_metrics are included.
        ignore_empty_gt: If True, classes with num_gt == 0 are excluded from the average
            (standard pycocotools behavior). If False, 0.0 is averaged in (EXP-001 behavior).

    Returns:
        (mAP50, mAP50_95) as a tuple of floats.
    """
    if not class_metrics:
        return 0.0, 0.0

    candidates = (
        classes_to_include
        if classes_to_include is not None
        else list(class_metrics.keys())
    )

    ap50_vals: list[float] = []
    ap50_95_vals: list[float] = []

    for cls_name in candidates:
        if cls_name not in class_metrics:
            continue
        vals = class_metrics[cls_name]
        if ignore_empty_gt and vals.get("num_gt", 1.0) == 0.0:
            continue
        ap50_vals.append(vals.get("ap50", 0.0))
        ap50_95_vals.append(vals.get("ap50_95", 0.0))

    if not ap50_vals:
        return 0.0, 0.0

    return float(np.mean(ap50_vals)), float(np.mean(ap50_95_vals))

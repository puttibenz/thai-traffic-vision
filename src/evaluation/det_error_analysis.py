"""Systematic error analysis module for object detection.

Classifies frame-level detection errors into 4 TIDE-style categories:
1. 'class_confusion': High IoU (>= 0.50) with GT of a different class.
2. 'localization_error': Same class as GT but poor overlap (0.10 <= IoU < 0.50) or duplicate box.
3. 'background_fp': Low IoU (< 0.10) with all GT boxes in the frame.
4. 'missed_gt_fn': GT box not successfully matched to any prediction (with subtags:
   'small_box', 'occluded', 'classification_miss', 'undetected').
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.core.geometry import iou_matrix

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]


def classify_frame_errors(
    image_id: str,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    img_shape: tuple[int, int] = (1080, 1920),
    iou_match_thr: float = 0.50,
    iou_bg_thr: float = 0.10,
    occlusion_iou_thr: float = 0.20,
) -> list[dict[str, Any]]:
    """Classify all detection errors in a single image frame.

    Args:
        image_id: Unique string identifier for the frame.
        pred_boxes: Array of shape (P, 4) in [x1, y1, x2, y2] format.
        pred_scores: Array of shape (P,) confidence scores in [0.0, 1.0].
        pred_classes: Array of shape (P,) integer class IDs in [0, 4].
        gt_boxes: Array of shape (G, 4) in [x1, y1, x2, y2] format.
        gt_classes: Array of shape (G,) integer class IDs in [0, 4].
        img_shape: (height, width) of the image for area / scale calculations.
        iou_match_thr: Minimum IoU for a valid match (default 0.50).
        iou_bg_thr: Threshold below which a prediction is considered pure background (default 0.10).
        occlusion_iou_thr: IoU between GTs above which a GT is flagged as occluded (default 0.20).

    Returns:
        List of error dictionaries describing individual error events.
    """
    errors: list[dict[str, Any]] = []

    pred_boxes = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
    pred_scores = np.asarray(pred_scores, dtype=np.float32).flatten()
    pred_classes = np.asarray(pred_classes, dtype=np.int64).flatten()

    gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    gt_classes = np.asarray(gt_classes, dtype=np.int64).flatten()

    num_preds = len(pred_boxes)
    num_gts = len(gt_boxes)

    # 1. Edge Case: No predictions and no GT -> zero errors
    if num_preds == 0 and num_gts == 0:
        return errors

    # Precompute pairwise IoU matrix (P, G)
    if num_preds > 0 and num_gts > 0:
        ious = iou_matrix(pred_boxes, gt_boxes)
    else:
        ious = np.zeros((num_preds, num_gts), dtype=np.float32)

    # Precompute GT-GT occlusion matrix (G, G)
    gt_occlusion = np.zeros(num_gts, dtype=bool)
    if num_gts > 1:
        gt_ious = iou_matrix(gt_boxes, gt_boxes)
        # Exclude self-overlap by setting diagonal to 0
        np.fill_diagonal(gt_ious, 0.0)
        gt_occlusion = np.any(gt_ious >= occlusion_iou_thr, axis=1)

    # Greedy matching tracking
    matched_gt: set[int] = set()
    covered_by_pred_error_gt: set[int] = set()

    # Sort predictions by descending confidence score
    if num_preds > 0:
        sort_order = np.argsort(-pred_scores, kind="stable")
    else:
        sort_order = np.empty(0, dtype=np.int64)

    # 2. Analyze Predictions (FP, Confusion, Localization, or True Positive)
    for p_idx in sort_order:
        p_box = pred_boxes[p_idx].tolist()
        p_score = float(pred_scores[p_idx])
        p_cls = int(pred_classes[p_idx])
        p_cls_name = TARGET_CLASSES[p_cls] if 0 <= p_cls < len(TARGET_CLASSES) else str(p_cls)

        if num_gts == 0:
            # Pure background False Positive
            errors.append(
                {
                    "image_id": image_id,
                    "error_type": "background_fp",
                    "subtag": "no_ground_truth_in_frame",
                    "severity_score": p_score,
                    "pred_box": p_box,
                    "pred_class": p_cls_name,
                    "pred_score": p_score,
                    "matched_gt_box": None,
                    "matched_gt_class": None,
                    "iou": 0.0,
                }
            )
            continue

        p_ious = ious[p_idx]
        best_gt_idx = int(np.argmax(p_ious))
        max_iou = float(p_ious[best_gt_idx])
        g_cls = int(gt_classes[best_gt_idx])
        g_cls_name = TARGET_CLASSES[g_cls] if 0 <= g_cls < len(TARGET_CLASSES) else str(g_cls)
        g_box = gt_boxes[best_gt_idx].tolist()

        if max_iou < iou_bg_thr:
            # Prediction has negligible overlap with any ground truth box
            errors.append(
                {
                    "image_id": image_id,
                    "error_type": "background_fp",
                    "subtag": "background_clutter",
                    "severity_score": p_score,
                    "pred_box": p_box,
                    "pred_class": p_cls_name,
                    "pred_score": p_score,
                    "matched_gt_box": None,
                    "matched_gt_class": None,
                    "iou": max_iou,
                }
            )
        elif max_iou >= iou_match_thr:
            if p_cls == g_cls:
                if best_gt_idx not in matched_gt:
                    # Valid True Positive! Not an error.
                    matched_gt.add(best_gt_idx)
                else:
                    # Duplicate detection on an already claimed GT
                    errors.append(
                        {
                            "image_id": image_id,
                            "error_type": "localization_error",
                            "subtag": "duplicate_box",
                            "severity_score": p_score,
                            "pred_box": p_box,
                            "pred_class": p_cls_name,
                            "pred_score": p_score,
                            "matched_gt_box": g_box,
                            "matched_gt_class": g_cls_name,
                            "iou": max_iou,
                        }
                    )
            else:
                # High overlap with GT, but predicted the wrong class!
                covered_by_pred_error_gt.add(best_gt_idx)
                errors.append(
                    {
                        "image_id": image_id,
                        "error_type": "class_confusion",
                        "subtag": f"{p_cls_name}_confused_as_{g_cls_name}",
                        "severity_score": p_score * max_iou,
                        "pred_box": p_box,
                        "pred_class": p_cls_name,
                        "pred_score": p_score,
                        "matched_gt_box": g_box,
                        "matched_gt_class": g_cls_name,
                        "iou": max_iou,
                    }
                )
        else:
            # iou_bg_thr <= max_iou < iou_match_thr
            covered_by_pred_error_gt.add(best_gt_idx)
            if p_cls == g_cls:
                errors.append(
                    {
                        "image_id": image_id,
                        "error_type": "localization_error",
                        "subtag": "poor_overlap",
                        "severity_score": p_score * (1.0 - max_iou),
                        "pred_box": p_box,
                        "pred_class": p_cls_name,
                        "pred_score": p_score,
                        "matched_gt_box": g_box,
                        "matched_gt_class": g_cls_name,
                        "iou": max_iou,
                    }
                )
            else:
                errors.append(
                    {
                        "image_id": image_id,
                        "error_type": "class_confusion",
                        "subtag": f"low_iou_{p_cls_name}_confused_as_{g_cls_name}",
                        "severity_score": p_score * max_iou,
                        "pred_box": p_box,
                        "pred_class": p_cls_name,
                        "pred_score": p_score,
                        "matched_gt_box": g_box,
                        "matched_gt_class": g_cls_name,
                        "iou": max_iou,
                    }
                )

    # 3. Analyze Unmatched Ground Truth (False Negatives)
    for g_idx in range(num_gts):
        if g_idx in matched_gt or g_idx in covered_by_pred_error_gt:
            continue

        g_box = gt_boxes[g_idx].tolist()
        g_cls = int(gt_classes[g_idx])
        g_cls_name = TARGET_CLASSES[g_cls] if 0 <= g_cls < len(TARGET_CLASSES) else str(g_cls)

        # Calculate box area in square pixels
        w_px = max(0.0, g_box[2] - g_box[0])
        h_px = max(0.0, g_box[3] - g_box[1])
        area_px = w_px * h_px

        subtags = []
        if area_px < 32.0 * 32.0:
            subtags.append("small_box")
        elif area_px < 96.0 * 96.0:
            subtags.append("medium_box")
        else:
            subtags.append("large_box")

        if gt_occlusion[g_idx]:
            subtags.append("occluded")

        # Determine if there was any prediction overlapping this GT
        if num_preds > 0:
            g_ious = ious[:, g_idx]
            max_p_idx = int(np.argmax(g_ious))
            max_iou_on_gt = float(g_ious[max_p_idx])
            best_pred_cls = int(pred_classes[max_p_idx])
            best_pred_cls_name = (
                TARGET_CLASSES[best_pred_cls]
                if 0 <= best_pred_cls < len(TARGET_CLASSES)
                else str(best_pred_cls)
            )
            best_pred_score = float(pred_scores[max_p_idx])
        else:
            max_iou_on_gt = 0.0
            best_pred_cls_name = None
            best_pred_score = 0.0

        if max_iou_on_gt >= iou_match_thr:
            subtags.append("classification_miss")
        elif max_iou_on_gt >= iou_bg_thr:
            subtags.append("localization_miss")
        else:
            subtags.append("completely_undetected")

        # Normalized severity score in [0.0, 1.0]: prioritize larger boxes relative to image area
        img_h, img_w = img_shape
        img_area = max(1.0, float(img_h * img_w))
        norm_area = min(1.0, area_px / (img_area * 0.05))
        severity = float(np.clip(np.sqrt(norm_area) * (1.0 - max_iou_on_gt), 0.0, 1.0))

        errors.append(
            {
                "image_id": image_id,
                "error_type": "missed_gt_fn",
                "subtag": "+".join(subtags),
                "severity_score": severity,
                "pred_box": None,
                "pred_class": best_pred_cls_name,
                "pred_score": best_pred_score,
                "matched_gt_box": g_box,
                "matched_gt_class": g_cls_name,
                "iou": max_iou_on_gt,
                "area_px": area_px,
            }
        )

    return errors


def select_stratified_top_errors(
    all_errors: list[dict[str, Any]],
    top_k: int = 50,
) -> list[dict[str, Any]]:
    """Select top-K worst errors stratified across the 4 TIDE error categories.

    Ensures all present error categories ('class_confusion', 'localization_error',
    'background_fp', 'missed_gt_fn') are represented in the top-K review sample,
    then fills remaining slots by global descending severity_score.
    """
    if len(all_errors) <= top_k:
        return sorted(all_errors, key=lambda x: x.get("severity_score", 0.0), reverse=True)

    categories = ["class_confusion", "localization_error", "background_fp", "missed_gt_fn"]
    quota_per_cat = max(1, top_k // len(categories))

    selected: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []

    for cat in categories:
        cat_errs = sorted(
            [e for e in all_errors if e.get("error_type") == cat],
            key=lambda x: x.get("severity_score", 0.0),
            reverse=True,
        )
        selected.extend(cat_errs[:quota_per_cat])
        remaining.extend(cat_errs[quota_per_cat:])

    # Also include any non-standard categories if present
    other_errs = [e for e in all_errors if e.get("error_type") not in categories]
    remaining.extend(other_errs)

    if len(selected) < top_k and remaining:
        remaining_sorted = sorted(
            remaining, key=lambda x: x.get("severity_score", 0.0), reverse=True
        )
        selected.extend(remaining_sorted[: top_k - len(selected)])

    return sorted(selected[:top_k], key=lambda x: x.get("severity_score", 0.0), reverse=True)


def aggregate_error_metrics(all_errors: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate error counts, category breakdowns, and top confusion pairs.

    Args:
        all_errors: Flat list of error dictionaries across all frames.

    Returns:
        Structured summary dictionary.
    """
    total_errors = len(all_errors)
    counts_by_type = {
        "class_confusion": 0,
        "localization_error": 0,
        "background_fp": 0,
        "missed_gt_fn": 0,
    }
    confusion_pairs: dict[str, int] = {}
    fn_subtags: dict[str, int] = {}

    for err in all_errors:
        etype = err.get("error_type", "unknown")
        if etype in counts_by_type:
            counts_by_type[etype] += 1

        if etype == "class_confusion":
            p_cls = err.get("pred_class")
            g_cls = err.get("matched_gt_class")
            if p_cls and g_cls:
                pair = f"{p_cls} -> {g_cls}"
                confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1

        elif etype == "missed_gt_fn":
            sub = err.get("subtag", "")
            for tag in sub.split("+"):
                fn_subtags[tag] = fn_subtags.get(tag, 0) + 1

    percentages = {
        etype: round((count / total_errors * 100.0), 2) if total_errors > 0 else 0.0
        for etype, count in counts_by_type.items()
    }

    # Sort confusion pairs
    sorted_pairs = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)

    return {
        "total_errors": total_errors,
        "category_counts": counts_by_type,
        "category_percentages": percentages,
        "top_confusion_pairs": [{"pair": k, "count": v} for k, v in sorted_pairs[:10]],
        "fn_subtag_counts": fn_subtags,
    }

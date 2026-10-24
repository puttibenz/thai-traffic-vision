"""Unit tests for detection error analysis module (src.evaluation.det_error_analysis)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.det_error_analysis import (
    aggregate_error_metrics,
    classify_frame_errors,
    select_stratified_top_errors,
)


def test_classify_frame_errors_perfect_match():
    """When predictions match ground truth perfectly, no errors should be emitted."""
    boxes = np.array([[10, 10, 100, 100]], dtype=np.float32)
    scores = np.array([0.95], dtype=np.float32)
    classes = np.array([0], dtype=np.int64)

    errors = classify_frame_errors(
        image_id="img_perfect",
        pred_boxes=boxes,
        pred_scores=scores,
        pred_classes=classes,
        gt_boxes=boxes,
        gt_classes=classes,
    )
    assert len(errors) == 0


def test_classify_frame_errors_class_confusion():
    """High IoU but mismatched class label must be flagged as class_confusion."""
    gt_boxes = np.array([[50, 50, 200, 200]], dtype=np.float32)
    gt_classes = np.array([2], dtype=np.int64)  # pickup

    pred_boxes = np.array([[52, 51, 198, 202]], dtype=np.float32)  # IoU ~0.95
    pred_scores = np.array([0.88], dtype=np.float32)
    pred_classes = np.array([0], dtype=np.int64)  # predicted car

    errors = classify_frame_errors(
        image_id="img_confused",
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        pred_classes=pred_classes,
        gt_boxes=gt_boxes,
        gt_classes=gt_classes,
    )

    # Should produce 1 class_confusion on the prediction side,
    # and 1 missed_gt_fn for the unmatched GT
    types = [e["error_type"] for e in errors]
    assert "class_confusion" in types
    assert types == ["class_confusion"]

    conf_err = next(e for e in errors if e["error_type"] == "class_confusion")
    assert conf_err["pred_class"] == "car"
    assert conf_err["matched_gt_class"] == "pickup"
    assert conf_err["iou"] > 0.90


def test_classify_frame_errors_localization_error():
    """Poor overlap (0.10 <= IoU < 0.50) with same class must be flagged as localization_error."""
    gt_boxes = np.array([[100, 100, 200, 200]], dtype=np.float32)
    gt_classes = np.array([1], dtype=np.int64)  # motorcycle

    # Shifted box with IoU around ~0.3
    pred_boxes = np.array([[150, 150, 250, 250]], dtype=np.float32)
    pred_scores = np.array([0.75], dtype=np.float32)
    pred_classes = np.array([1], dtype=np.int64)

    errors = classify_frame_errors(
        image_id="img_loc",
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        pred_classes=pred_classes,
        gt_boxes=gt_boxes,
        gt_classes=gt_classes,
    )

    loc_errs = [e for e in errors if e["error_type"] == "localization_error"]
    assert len(loc_errs) == 1
    assert loc_errs[0]["subtag"] == "poor_overlap"


def test_classify_frame_errors_duplicate_box():
    """Second prediction on same GT box must be flagged as duplicate_box."""
    gt_boxes = np.array([[10, 10, 100, 100]], dtype=np.float32)
    gt_classes = np.array([0], dtype=np.int64)

    # Two predictions covering the same GT box
    pred_boxes = np.array([[10, 10, 100, 100], [12, 12, 98, 98]], dtype=np.float32)
    pred_scores = np.array([0.90, 0.70], dtype=np.float32)
    pred_classes = np.array([0, 0], dtype=np.int64)

    errors = classify_frame_errors(
        image_id="img_dup",
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        pred_classes=pred_classes,
        gt_boxes=gt_boxes,
        gt_classes=gt_classes,
    )

    assert len(errors) == 1
    assert errors[0]["error_type"] == "localization_error"
    assert errors[0]["subtag"] == "duplicate_box"
    assert errors[0]["pred_score"] == pytest.approx(0.70, abs=1e-4)


def test_classify_frame_errors_background_fp():
    """Prediction in empty area must be flagged as background_fp."""
    gt_boxes = np.array([[10, 10, 50, 50]], dtype=np.float32)
    gt_classes = np.array([0], dtype=np.int64)

    pred_boxes = np.array([[500, 500, 600, 600]], dtype=np.float32)
    pred_scores = np.array([0.65], dtype=np.float32)
    pred_classes = np.array([0], dtype=np.int64)

    errors = classify_frame_errors(
        image_id="img_bg",
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        pred_classes=pred_classes,
        gt_boxes=gt_boxes,
        gt_classes=gt_classes,
    )

    bg_errs = [e for e in errors if e["error_type"] == "background_fp"]
    assert len(bg_errs) == 1
    assert bg_errs[0]["iou"] == 0.0


def test_classify_frame_errors_missed_gt_tags():
    """Completely missed small occluded GT must be tagged appropriately."""
    # Two overlapping GT boxes (small boxes < 32px)
    gt_boxes = np.array(
        [
            [10, 10, 30, 30],  # area = 400 < 1024 -> small_box
            [15, 15, 35, 35],  # overlapping -> occluded
        ],
        dtype=np.float32,
    )
    gt_classes = np.array([1, 1], dtype=np.int64)

    # Zero predictions
    pred_boxes = np.zeros((0, 4), dtype=np.float32)
    pred_scores = np.zeros(0, dtype=np.float32)
    pred_classes = np.zeros(0, dtype=np.int64)

    errors = classify_frame_errors(
        image_id="img_fn",
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        pred_classes=pred_classes,
        gt_boxes=gt_boxes,
        gt_classes=gt_classes,
    )

    assert len(errors) == 2
    for err in errors:
        assert err["error_type"] == "missed_gt_fn"
        assert "small_box" in err["subtag"]
        assert "occluded" in err["subtag"]
        assert "completely_undetected" in err["subtag"]


def test_classify_frame_errors_empty_frame():
    """Frame with zero predictions and zero GT returns empty errors list."""
    errors = classify_frame_errors(
        image_id="img_empty",
        pred_boxes=np.zeros((0, 4), dtype=np.float32),
        pred_scores=np.zeros(0, dtype=np.float32),
        pred_classes=np.zeros(0, dtype=np.int64),
        gt_boxes=np.zeros((0, 4), dtype=np.float32),
        gt_classes=np.zeros(0, dtype=np.int64),
    )
    assert errors == []


def test_aggregate_error_metrics():
    """Summary aggregation computes correct counts and top confusion pairs."""
    errors = [
        {"error_type": "class_confusion", "pred_class": "car", "matched_gt_class": "pickup"},
        {"error_type": "class_confusion", "pred_class": "car", "matched_gt_class": "pickup"},
        {"error_type": "class_confusion", "pred_class": "pickup", "matched_gt_class": "truck"},
        {"error_type": "localization_error"},
        {"error_type": "background_fp"},
        {"error_type": "missed_gt_fn", "subtag": "small_box+occluded"},
    ]

    summary = aggregate_error_metrics(errors)
    assert summary["total_errors"] == 6
    assert summary["category_counts"]["class_confusion"] == 3
    assert summary["top_confusion_pairs"][0]["pair"] == "car -> pickup"
    assert summary["top_confusion_pairs"][0]["count"] == 2
    assert summary["fn_subtag_counts"]["small_box"] == 1


def test_select_stratified_top_errors_represents_all_categories():
    """Stratified top-K selection includes all 4 categories even if one dominates in count."""
    errors = []
    for i in range(40):
        errors.append(
            {
                "image_id": f"fn_{i}",
                "error_type": "missed_gt_fn",
                "severity_score": 0.99,
            }
        )
    for cat in ["class_confusion", "localization_error", "background_fp"]:
        for i in range(5):
            errors.append(
                {
                    "image_id": f"{cat}_{i}",
                    "error_type": cat,
                    "severity_score": 0.50 - i * 0.05,
                }
            )

    top_20 = select_stratified_top_errors(errors, top_k=20)
    assert len(top_20) == 20
    selected_cats = {e["error_type"] for e in top_20}
    assert selected_cats == {
        "class_confusion",
        "localization_error",
        "background_fp",
        "missed_gt_fn",
    }

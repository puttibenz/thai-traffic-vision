"""Tests for detection metrics: PR curves, AP, mAP, and parity with pycocotools.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.core.geometry import cxcywh_to_xyxy, xyxy_to_xywh
from src.detection.metrics import (
    compute_ap,
    compute_map,
    compute_pr_curve,
    evaluate_class_ap,
    match_detections_single_image,
)


class TestComputeAP:
    def test_empty_ap(self) -> None:
        recalls = np.array([], dtype=np.float32)
        precisions = np.array([], dtype=np.float32)
        assert compute_ap(recalls, precisions) == 0.0

    def test_perfect_ap(self) -> None:
        recalls = np.array([0.2, 0.5, 1.0], dtype=np.float32)
        precisions = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        # Precision is 1.0 at all recall points from 0.0 to 1.0
        assert np.isclose(compute_ap(recalls, precisions), 1.0)

    def test_known_101_point_interpolation(self) -> None:
        # Step curve:
        # For recall in [0.0, 0.5], precision is 1.0
        # For recall in (0.5, 1.0], precision is 0.5
        recalls = np.array([0.5, 1.0], dtype=np.float32)
        precisions = np.array([1.0, 0.5], dtype=np.float32)

        # 101 points: 0.00, 0.01, ..., 0.50 (51 points) have max precision 1.0
        # 0.51, 0.52, ..., 1.00 (50 points) have max precision 0.5
        # Expected AP = (51 * 1.0 + 50 * 0.5) / 101 = (51 + 25) / 101 = 76 / 101 ≈ 0.752475
        expected_ap = 76.0 / 101.0
        ap = compute_ap(recalls, precisions)
        assert np.isclose(ap, expected_ap, atol=1e-4)

    def test_precision_envelope_monotonically_decreasing(self) -> None:
        # Precision fluctuates: [0.8, 1.0, 0.6]
        # In COCO 101-point interpolation: p_interp(r) = max_{r' >= r} p(r')
        # So at recall <= 0.2, the max precision for r' >= r is 1.0 (from recall 0.5)
        recalls = np.array([0.2, 0.5, 1.0], dtype=np.float32)
        precisions = np.array([0.8, 1.0, 0.6], dtype=np.float32)
        ap = compute_ap(recalls, precisions)
        # Must be >= 0.6 and <= 1.0
        assert 0.6 <= ap <= 1.0


class TestMatchDetectionsSingleImage:
    def test_greedy_duplicate_suppression(self) -> None:
        # 1 GT box, 2 overlapping predictions for that GT
        gt_boxes = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
        pred_boxes = np.array(
            [
                [0.0, 0.0, 10.0, 10.0],  # Higher score, IoU = 1.0 -> TP
                [0.5, 0.5, 10.5, 10.5],  # Lower score, overlaps same GT -> FP
            ],
            dtype=np.float32,
        )
        pred_scores = np.array([0.9, 0.8], dtype=np.float32)

        tp, fp = match_detections_single_image(pred_boxes, pred_scores, gt_boxes, iou_thr=0.5)
        assert np.array_equal(tp, [1.0, 0.0])
        assert np.array_equal(fp, [0.0, 1.0])

    def test_empty_ground_truth(self) -> None:
        gt_boxes = np.zeros((0, 4), dtype=np.float32)
        pred_boxes = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
        pred_scores = np.array([0.9], dtype=np.float32)

        tp, fp = match_detections_single_image(pred_boxes, pred_scores, gt_boxes, iou_thr=0.5)
        assert np.array_equal(tp, [0.0])
        assert np.array_equal(fp, [1.0])


class TestPRCurve:
    def test_pr_curve_calculation(self) -> None:
        # 3 predictions for 2 GT instances: TP, FP, TP
        tp = np.array([1.0, 0.0, 1.0], dtype=np.float32)
        fp = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        num_gt = 2

        recalls, precisions = compute_pr_curve(tp, fp, num_gt)
        # Cum TP: [1, 1, 2]
        # Cum FP: [0, 1, 1]
        # Recalls: [1/2, 1/2, 2/2] = [0.5, 0.5, 1.0]
        # Precisions: [1/1, 1/2, 2/3] = [1.0, 0.5, 0.6667]
        assert np.allclose(recalls, [0.5, 0.5, 1.0])
        assert np.allclose(precisions, [1.0, 0.5, 2.0 / 3.0])


class TestComputeMeanAP:
    def test_compute_map(self) -> None:
        class_metrics = {
            "car": {"ap50": 0.80, "ap50_95": 0.60},
            "motorcycle": {"ap50": 0.60, "ap50_95": 0.40},
            "pickup": {"ap50": 0.70, "ap50_95": 0.50},
        }
        m_ap50, m_ap50_95 = compute_map(class_metrics)
        assert np.isclose(m_ap50, 0.70)
        assert np.isclose(m_ap50_95, 0.50)

    def test_compute_map_filtered(self) -> None:
        class_metrics = {
            "car": {"ap50": 0.80, "ap50_95": 0.60},
            "motorcycle": {"ap50": 0.60, "ap50_95": 0.40},
            "pickup": {"ap50": 0.00, "ap50_95": 0.00},
        }
        # Exclude pickup for 4-class mapped comparison
        m_ap50, m_ap50_95 = compute_map(class_metrics, classes_to_include=["car", "motorcycle"])
        assert np.isclose(m_ap50, 0.70)
        assert np.isclose(m_ap50_95, 0.50)

    def test_compute_map_ignore_empty_gt(self) -> None:
        class_metrics = {
            "car": {"ap50": 0.80, "ap50_95": 0.60, "num_gt": 10},
            "pickup": {"ap50": 0.00, "ap50_95": 0.00, "num_gt": 0},
        }
        # With ignore_empty_gt=False: averages in pickup (0.40, 0.30)
        m50_all, m50_95_all = compute_map(class_metrics, ignore_empty_gt=False)
        assert np.isclose(m50_all, 0.40)
        assert np.isclose(m50_95_all, 0.30)

        # With ignore_empty_gt=True: excludes pickup (0.80, 0.60)
        m50_valid, m50_95_valid = compute_map(class_metrics, ignore_empty_gt=True)
        assert np.isclose(m50_valid, 0.80)
        assert np.isclose(m50_95_valid, 0.60)


class TestParityWithPycocotools:
    def test_coco_ap_parity_synthetic(self) -> None:
        """Compare custom compute_ap with pycocotools 101-point evaluation."""
        pytest.importorskip("pycocotools")
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        # Create a mini synthetic COCO dataset
        coco_gt_dict = {
            "images": [{"id": 1, "width": 640, "height": 640}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10, 10, 50, 50],
                    "area": 2500,
                    "iscrowd": 0,
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [100, 100, 60, 60],
                    "area": 3600,
                    "iscrowd": 0,
                },
            ],
            "categories": [{"id": 1, "name": "vehicle"}],
        }

        coco_gt = COCO()
        coco_gt.dataset = coco_gt_dict
        coco_gt.createIndex()

        # Predictions: 1 exact match (TP), 1 slightly offset match (TP), 1 false positive
        coco_dt_dict = [
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 50], "score": 0.95},
            {"image_id": 1, "category_id": 1, "bbox": [105, 105, 60, 60], "score": 0.85},
            {"image_id": 1, "category_id": 1, "bbox": [300, 300, 40, 40], "score": 0.50},
        ]
        coco_dt = coco_gt.loadRes(coco_dt_dict)

        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        coco_ap50 = float(coco_eval.stats[1])  # AP@50
        coco_ap50_95 = float(coco_eval.stats[0])  # AP@[.5:.95]

        # Evaluate with custom evaluate_class_ap
        gt_boxes = {
            1: np.array([[10, 10, 60, 60], [100, 100, 160, 160]], dtype=np.float32)
        }
        pred_boxes = np.array(
            [
                [10, 10, 60, 60],
                [105, 105, 165, 165],
                [300, 300, 340, 340],
            ],
            dtype=np.float32,
        )
        pred_scores = np.array([0.95, 0.85, 0.50], dtype=np.float32)
        pred_img_indices = np.array([1, 1, 1], dtype=np.int64)

        custom_res = evaluate_class_ap(
            pred_boxes_all=pred_boxes,
            pred_scores_all=pred_scores,
            pred_img_indices=pred_img_indices,
            gt_boxes_per_img=gt_boxes,
            num_total_gt=2,
        )

        assert abs(custom_res["ap50"] - coco_ap50) < 0.005
        assert abs(custom_res["ap50_95"] - coco_ap50_95) < 0.005

    def test_coco_ap_parity_on_det_eval_v0(self) -> None:
        """Reference Parity Test against pycocotools on real det_eval v0 label distribution."""
        labels_dir = Path("data/eval/det_eval/labels")
        if not labels_dir.exists():
            pytest.skip("det_eval v0 labels not found")

        label_files = sorted(labels_dir.glob("*.txt"))
        if len(label_files) == 0:
            pytest.skip("No label files found in det_eval v0")

        pytest.importorskip("pycocotools")
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        rng = np.random.default_rng(42)
        img_w, img_h = 1920.0, 1080.0

        coco_gt_dict = {
            "images": [],
            "annotations": [],
            "categories": [
                {"id": 0, "name": "car"},
                {"id": 1, "name": "motorcycle"},
                {"id": 2, "name": "pickup"},
                {"id": 3, "name": "truck"},
                {"id": 4, "name": "bus"},
            ],
        }

        ann_id = 1
        gt_boxes_by_class: dict[int, dict[int, np.ndarray]] = {c: {} for c in range(5)}
        total_gt_by_class: dict[int, int] = {c: 0 for c in range(5)}

        coco_dt_dict = []
        pred_boxes_by_class: dict[int, list[np.ndarray]] = {c: [] for c in range(5)}
        pred_scores_by_class: dict[int, list[float]] = {c: [] for c in range(5)}
        pred_img_by_class: dict[int, list[int]] = {c: [] for c in range(5)}

        for img_idx, lbl_file in enumerate(label_files):
            coco_gt_dict["images"].append(
                {"id": img_idx, "width": int(img_w), "height": int(img_h)}
            )

            raw_lines = lbl_file.read_text(encoding="utf-8").splitlines()
            lines = [raw_line.strip() for raw_line in raw_lines if raw_line.strip()]
            img_gts_per_class: dict[int, list[list[float]]] = {c: [] for c in range(5)}

            for line in lines:
                parts = line.split()
                cls_id = int(parts[0])
                cx, cy, w, h = (
                    float(parts[1]) * img_w,
                    float(parts[2]) * img_h,
                    float(parts[3]) * img_w,
                    float(parts[4]) * img_h,
                )
                box_xyxy = cxcywh_to_xyxy(np.array([cx, cy, w, h], dtype=np.float32)).tolist()
                box_xywh = xyxy_to_xywh(np.array(box_xyxy)).tolist()

                img_gts_per_class[cls_id].append(box_xyxy)
                total_gt_by_class[cls_id] += 1

                coco_gt_dict["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": img_idx,
                        "category_id": cls_id,
                        "bbox": [box_xywh[0], box_xywh[1], box_xywh[2], box_xywh[3]],
                        "area": box_xywh[2] * box_xywh[3],
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

                # Generate a perturbed prediction to test matching parity
                jitter = rng.uniform(-4.0, 4.0, size=4).astype(np.float32)
                p_box_xyxy = np.clip(np.array(box_xyxy) + jitter, 0.0, [img_w, img_h, img_w, img_h])
                p_box_xywh = xyxy_to_xywh(p_box_xyxy).tolist()
                score = float(rng.uniform(0.3, 0.98))

                coco_dt_dict.append(
                    {
                        "image_id": img_idx,
                        "category_id": cls_id,
                        "bbox": [p_box_xywh[0], p_box_xywh[1], p_box_xywh[2], p_box_xywh[3]],
                        "score": score,
                    }
                )
                pred_boxes_by_class[cls_id].append(p_box_xyxy)
                pred_scores_by_class[cls_id].append(score)
                pred_img_by_class[cls_id].append(img_idx)

            for c in range(5):
                gt_boxes_by_class[c][img_idx] = (
                    np.array(img_gts_per_class[c], dtype=np.float32)
                    if img_gts_per_class[c]
                    else np.zeros((0, 4), dtype=np.float32)
                )

        # 1. Run pycocotools
        coco_gt = COCO()
        coco_gt.dataset = coco_gt_dict
        coco_gt.createIndex()

        coco_dt = coco_gt.loadRes(coco_dt_dict)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        coco_map50 = float(coco_eval.stats[1])
        coco_map50_95 = float(coco_eval.stats[0])

        # 2. Run custom evaluate_class_ap & compute_map
        class_names = ["car", "motorcycle", "pickup", "truck", "bus"]
        custom_metrics: dict[str, dict[str, float]] = {}

        for c in range(5):
            cls_name = class_names[c]
            p_boxes = (
                np.array(pred_boxes_by_class[c], dtype=np.float32)
                if pred_boxes_by_class[c]
                else np.zeros((0, 4), dtype=np.float32)
            )
            p_scores = (
                np.array(pred_scores_by_class[c], dtype=np.float32)
                if pred_scores_by_class[c]
                else np.zeros((0,), dtype=np.float32)
            )
            p_imgs = (
                np.array(pred_img_by_class[c], dtype=np.int64)
                if pred_img_by_class[c]
                else np.zeros((0,), dtype=np.int64)
            )

            metrics = evaluate_class_ap(
                pred_boxes_all=p_boxes,
                pred_scores_all=p_scores,
                pred_img_indices=p_imgs,
                gt_boxes_per_img=gt_boxes_by_class[c],
                num_total_gt=total_gt_by_class[c],
            )
            custom_metrics[cls_name] = metrics

        # Since pickup has num_gt=0 in det_eval v0, pycocotools excludes it.
        # With ignore_empty_gt=True, custom_map matches pycocotools!
        custom_map50, custom_map50_95 = compute_map(custom_metrics, ignore_empty_gt=True)

        assert abs(custom_map50 - coco_map50) <= 0.005, (
            f"mAP@50 mismatch: custom={custom_map50:.4f}, coco={coco_map50:.4f}"
        )
        assert abs(custom_map50_95 - coco_map50_95) <= 0.005, (
            f"mAP@50-95 mismatch: custom={custom_map50_95:.4f}, coco={coco_map50_95:.4f}"
        )

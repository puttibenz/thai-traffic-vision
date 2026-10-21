"""Tests for core geometry and bounding box operations.

Parity tests compare custom implementations against torchvision.ops.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torchvision.ops as tv_ops

from src.core.geometry import (
    batched_nms,
    cxcywh_to_xyxy,
    iou_matrix,
    nms,
    scale_boxes,
    xywh_to_xyxy,
    xyxy_to_cxcywh,
    xyxy_to_xywh,
)


class TestBoxFormatConversions:
    def test_xyxy_to_xywh_and_back(self) -> None:
        boxes_xyxy = np.array(
            [
                [10.0, 20.0, 50.0, 80.0],
                [0.0, 0.0, 100.0, 200.0],
            ],
            dtype=np.float32,
        )
        boxes_xywh = xyxy_to_xywh(boxes_xyxy)
        expected_xywh = np.array(
            [
                [10.0, 20.0, 40.0, 60.0],
                [0.0, 0.0, 100.0, 200.0],
            ],
            dtype=np.float32,
        )
        assert np.allclose(boxes_xywh, expected_xywh)
        recovered = xywh_to_xyxy(boxes_xywh)
        assert np.allclose(recovered, boxes_xyxy)

    def test_xyxy_to_cxcywh_and_back(self) -> None:
        boxes_xyxy = np.array(
            [
                [10.0, 20.0, 50.0, 80.0],
                [0.0, 0.0, 100.0, 200.0],
            ],
            dtype=np.float32,
        )
        boxes_cxcywh = xyxy_to_cxcywh(boxes_xyxy)
        expected_cxcywh = np.array(
            [
                [30.0, 50.0, 40.0, 60.0],
                [50.0, 100.0, 100.0, 200.0],
            ],
            dtype=np.float32,
        )
        assert np.allclose(boxes_cxcywh, expected_cxcywh)
        recovered = cxcywh_to_xyxy(boxes_cxcywh)
        assert np.allclose(recovered, boxes_xyxy)


class TestScaleBoxes:
    def test_scale_boxes_uniform_centered(self) -> None:
        # Original 1080x1920 (h, w), resized to 640x640 with letterbox.
        # Scale = min(640/1080, 640/1920) = 640/1920 = 1/3 = 0.333333
        # Rescaled image: h_new = 1080 * (1/3) = 360, w_new = 1920 * (1/3) = 640
        # Padding: pad_w = (640-640)/2 = 0, pad_h = (640-360)/2 = 140
        # Box in letterbox image: [x1=0, y1=140, x2=640, y2=500]
        # should map back to [0, 0, 1920, 1080]
        boxes_letterbox = np.array([[0.0, 140.0, 640.0, 500.0]], dtype=np.float32)
        scaled = scale_boxes(
            boxes=boxes_letterbox,
            current_shape=(640, 640),
            original_shape=(1080, 1920),
        )
        assert np.allclose(scaled[0], [0.0, 0.0, 1920.0, 1080.0], atol=1e-2)

    def test_scale_boxes_clipping(self) -> None:
        # Boxes slightly outside image boundaries should be clipped
        boxes = np.array([[-10.0, -10.0, 700.0, 700.0]], dtype=np.float32)
        scaled = scale_boxes(boxes, current_shape=(640, 640), original_shape=(100, 100))
        assert scaled[0, 0] >= 0.0
        assert scaled[0, 1] >= 0.0
        assert scaled[0, 2] <= 100.0
        assert scaled[0, 3] <= 100.0


class TestIoUMatrix:
    def test_disjoint_boxes(self) -> None:
        box_a = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
        box_b = np.array([[20.0, 20.0, 30.0, 30.0]], dtype=np.float32)
        iou = iou_matrix(box_a, box_b)
        assert iou.shape == (1, 1)
        assert iou[0, 0] == 0.0

    def test_identical_boxes(self) -> None:
        boxes = np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [5.0, 5.0, 15.0, 15.0],
            ],
            dtype=np.float32,
        )
        iou = iou_matrix(boxes, boxes)
        assert iou.shape == (2, 2)
        assert np.isclose(iou[0, 0], 1.0)
        assert np.isclose(iou[1, 1], 1.0)

    def test_known_overlap(self) -> None:
        # Box A: [0, 0, 10, 10] -> area 100
        # Box B: [5, 0, 15, 10] -> area 100
        # Intersection: [5, 0, 10, 10] -> w=5, h=10, area 50
        # Union: 100 + 100 - 50 = 150
        # IoU: 50 / 150 = 1/3
        box_a = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
        box_b = np.array([[5.0, 0.0, 15.0, 10.0]], dtype=np.float32)
        iou = iou_matrix(box_a, box_b)
        assert np.isclose(iou[0, 0], 50.0 / 150.0)

    def test_empty_input(self) -> None:
        boxes_a = np.zeros((0, 4), dtype=np.float32)
        boxes_b = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
        iou = iou_matrix(boxes_a, boxes_b)
        assert iou.shape == (0, 1)

        iou2 = iou_matrix(boxes_b, boxes_a)
        assert iou2.shape == (1, 0)


class TestNMS:
    def test_empty_nms(self) -> None:
        boxes = np.zeros((0, 4), dtype=np.float32)
        scores = np.zeros((0,), dtype=np.float32)
        keep = nms(boxes, scores, iou_thr=0.5)
        assert len(keep) == 0
        assert keep.dtype == np.int64

    def test_simple_suppression(self) -> None:
        # Two highly overlapping boxes, higher score should suppress lower score
        boxes = np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [0.5, 0.5, 10.5, 10.5],
                [50.0, 50.0, 60.0, 60.0],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        keep = nms(boxes, scores, iou_thr=0.5)
        assert 0 in keep
        assert 1 not in keep
        assert 2 in keep


class TestParityWithTorchvision:
    @pytest.mark.parametrize("seed", [42, 100, 2026])
    def test_nms_parity_random_boxes(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        num_boxes = 60

        # Generate random boxes: x1, y1, w, h
        x1 = rng.uniform(0, 500, size=num_boxes)
        y1 = rng.uniform(0, 500, size=num_boxes)
        w = rng.uniform(20, 150, size=num_boxes)
        h = rng.uniform(20, 150, size=num_boxes)
        boxes = np.stack([x1, y1, x1 + w, y1 + h], axis=1).astype(np.float32)
        scores = rng.uniform(0.1, 0.99, size=num_boxes).astype(np.float32)

        iou_thr = 0.5

        # Custom NMS
        custom_keep = nms(boxes, scores, iou_thr=iou_thr)

        # Torchvision NMS
        tv_boxes = torch.from_numpy(boxes)
        tv_scores = torch.from_numpy(scores)
        tv_keep = tv_ops.nms(tv_boxes, tv_scores, iou_threshold=iou_thr).numpy()

        assert np.array_equal(custom_keep, tv_keep), (
            f"NMS indices do not match torchvision. "
            f"Custom: {custom_keep.tolist()}, Torchvision: {tv_keep.tolist()}"
        )

    @pytest.mark.parametrize("seed", [42, 2026])
    def test_batched_nms_parity_random_boxes(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        num_boxes = 80

        x1 = rng.uniform(0, 400, size=num_boxes)
        y1 = rng.uniform(0, 400, size=num_boxes)
        w = rng.uniform(20, 120, size=num_boxes)
        h = rng.uniform(20, 120, size=num_boxes)
        boxes = np.stack([x1, y1, x1 + w, y1 + h], axis=1).astype(np.float32)
        scores = rng.uniform(0.1, 0.99, size=num_boxes).astype(np.float32)
        class_ids = rng.integers(0, 5, size=num_boxes).astype(np.int64)

        iou_thr = 0.5

        custom_keep = batched_nms(boxes, scores, class_ids, iou_thr=iou_thr)

        tv_boxes = torch.from_numpy(boxes)
        tv_scores = torch.from_numpy(scores)
        tv_idxs = torch.from_numpy(class_ids)
        tv_keep = tv_ops.batched_nms(tv_boxes, tv_scores, tv_idxs, iou_threshold=iou_thr).numpy()

        assert np.array_equal(custom_keep, tv_keep), (
            f"Batched NMS indices do not match torchvision. "
            f"Custom: {custom_keep.tolist()}, Torchvision: {tv_keep.tolist()}"
        )

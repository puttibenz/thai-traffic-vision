"""Unit tests for Hungarian data association module (Issue #17 / W05-2)."""

from __future__ import annotations

import numpy as np

from src.tracking.association import associate_detections_to_trackers, iou_cost_matrix


class TestDataAssociation:
    def test_cost_matrix_dimensions_and_values(self):
        dets = np.array(
            [
                [0, 0, 10, 10],
                [20, 20, 30, 30],
            ],
            dtype=np.float32,
        )
        trks = np.array(
            [
                [0, 0, 10, 10],  # IoU = 1.0 -> cost = 0.0
                [100, 100, 110, 110],  # IoU = 0.0 -> cost = 1.0
            ],
            dtype=np.float32,
        )

        cost = iou_cost_matrix(dets, trks)
        assert cost.shape == (2, 2)
        assert cost[0, 0] == 0.0
        assert cost[0, 1] == 1.0

    def test_class_aware_penalty(self):
        dets = np.array([[0, 0, 10, 10]], dtype=np.float32)
        trks = np.array([[0, 0, 10, 10]], dtype=np.float32)

        # Different classes: det=car(0), trk=motorcycle(1)
        cost_aware = iou_cost_matrix(
            dets, trks, det_classes=np.array([0]), trk_classes=np.array([1]), class_aware=True
        )
        assert cost_aware[0, 0] >= 1e5

        # Class agnostic: ignores class difference
        cost_agnostic = iou_cost_matrix(
            dets, trks, det_classes=np.array([0]), trk_classes=np.array([1]), class_aware=False
        )
        assert cost_agnostic[0, 0] == 0.0

    def test_perfect_1to1_association(self):
        dets = np.array(
            [
                [10, 10, 50, 50],
                [100, 100, 150, 150],
            ],
            dtype=np.float32,
        )
        trks = np.array(
            [
                [12, 11, 51, 49],
                [99, 102, 152, 148],
            ],
            dtype=np.float32,
        )

        matches, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            dets, trks, iou_threshold=0.5
        )
        assert len(matches) == 2
        assert len(unmatched_dets) == 0
        assert len(unmatched_trks) == 0
        # det 0 matches trk 0, det 1 matches trk 1
        assert (matches[0] == [0, 0]).all()
        assert (matches[1] == [1, 1]).all()

    def test_low_iou_rejection(self):
        dets = np.array([[0, 0, 10, 10]], dtype=np.float32)
        # Shifted box with low overlap
        trks = np.array([[8, 8, 18, 18]], dtype=np.float32)

        matches, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            dets, trks, iou_threshold=0.5
        )
        assert len(matches) == 0
        assert len(unmatched_dets) == 1
        assert len(unmatched_trks) == 1

    def test_edge_cases_empty_inputs(self):
        dets = np.array([[10, 10, 50, 50]], dtype=np.float32)
        empty_boxes = np.zeros((0, 4), dtype=np.float32)

        # 0 trackers
        m1, ud1, ut1 = associate_detections_to_trackers(dets, empty_boxes)
        assert len(m1) == 0
        assert list(ud1) == [0]
        assert len(ut1) == 0

        # 0 detections
        m2, ud2, ut2 = associate_detections_to_trackers(empty_boxes, dets)
        assert len(m2) == 0
        assert len(ud2) == 0
        assert list(ut2) == [0]

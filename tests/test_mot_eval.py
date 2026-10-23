"""Unit tests and reference parity tests for MOT evaluation module (Issue #19 / W05-4)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.mot_eval import evaluate_mot_sequence


class TestMOTEvaluation:
    def test_perfect_tracking_metrics(self):
        """When predictions match ground truth tracks exactly, MOTA=1.0, IDF1=1.0, IDSW=0."""
        gt_frames = {
            1: [(1, [10, 10, 50, 50], 1.0, 0), (2, [100, 100, 150, 150], 1.0, 1)],
            2: [(1, [15, 12, 55, 52], 1.0, 0), (2, [105, 102, 155, 152], 1.0, 1)],
            3: [(1, [20, 14, 60, 54], 1.0, 0), (2, [110, 104, 160, 154], 1.0, 1)],
        }
        pred_frames = {
            1: [(1, [10, 10, 50, 50], 1.0, 0), (2, [100, 100, 150, 150], 1.0, 1)],
            2: [(1, [15, 12, 55, 52], 1.0, 0), (2, [105, 102, 155, 152], 1.0, 1)],
            3: [(1, [20, 14, 60, 54], 1.0, 0), (2, [110, 104, 160, 154], 1.0, 1)],
        }

        res = evaluate_mot_sequence(gt_frames, pred_frames, iou_thr=0.5)
        assert res["total_gt"] == 6
        assert res["total_fp"] == 0
        assert res["total_fn"] == 0
        assert res["total_idsw"] == 0
        assert res["mota"] == 1.0
        assert res["idf1"] == 1.0

    def test_id_switch_detection(self):
        """When tracker swaps identity midway, IDSW must increment and MOTA/IDF1 decrease."""
        gt_frames = {
            1: [(1, [10, 10, 50, 50], 1.0, 0)],
            2: [(1, [15, 12, 55, 52], 1.0, 0)],
            3: [(1, [20, 14, 60, 54], 1.0, 0)],
        }
        # Tracker calls it ID 1 in frame 1, but then jumps to ID 2 in frame 2 and 3
        pred_frames = {
            1: [(1, [10, 10, 50, 50], 1.0, 0)],
            2: [(2, [15, 12, 55, 52], 1.0, 0)],
            3: [(2, [20, 14, 60, 54], 1.0, 0)],
        }

        res = evaluate_mot_sequence(gt_frames, pred_frames, iou_thr=0.5)
        assert res["total_gt"] == 3
        assert res["total_idsw"] == 1
        assert res["total_fp"] == 0
        assert res["total_fn"] == 0
        # MOTA = 1 - (0 + 0 + 1) / 3 = 0.6667
        assert res["mota"] == pytest.approx(2.0 / 3.0, abs=1e-3)
        # IDF1: max match matches ID 2 (2 frames), 1 frame unmatched
        assert res["idf1"] < 1.0

    def test_id_switch_across_missing_frame(self):
        """When vehicle is missing for 1 frame and re-emerges with different ID, counts as IDSW."""
        gt_frames = {
            1: [(1, [10, 10, 50, 50], 1.0, 0)],
            # frame 2 missed by detector (FN)
            3: [(1, [20, 20, 60, 60], 1.0, 0)],
        }
        pred_frames = {
            1: [(10, [10, 10, 50, 50], 1.0, 0)],
            3: [(99, [20, 20, 60, 60], 1.0, 0)],  # Re-assigned as 99 instead of 10
        }
        res = evaluate_mot_sequence(gt_frames, pred_frames, iou_thr=0.5)
        assert res["total_idsw"] == 1

    def test_reference_parity_with_motmetrics_library(self):
        """Parity test comparing custom evaluate_mot_sequence against py-motmetrics library."""
        # Monkey patch numpy float compatibility for motmetrics
        if not hasattr(np, "asfarray"):
            np.asfarray = np.asarray
        if not hasattr(np, "float"):
            np.float = float

        import motmetrics as mm

        acc = mm.MOTAccumulator(auto_id=True)

        gt_frames = {
            1: [(1, [10, 10, 50, 50], 1.0, 0), (2, [100, 100, 150, 150], 1.0, 0)],
            2: [(1, [12, 10, 52, 50], 1.0, 0), (2, [105, 100, 155, 150], 1.0, 0)],
            3: [(1, [14, 10, 54, 50], 1.0, 0)],  # vehicle 2 left
        }

        # Predictions with 1 false alarm in frame 2 and 1 ID switch in frame 3
        pred_frames = {
            1: [(10, [10, 10, 50, 50], 1.0, 0), (20, [100, 100, 150, 150], 1.0, 0)],
            2: [
                (10, [12, 10, 52, 50], 1.0, 0),
                (20, [105, 100, 155, 150], 1.0, 0),
                (30, [500, 500, 550, 550], 0.8, 0),  # FP
            ],
            3: [(99, [14, 10, 54, 50], 1.0, 0)],  # ID switch from 10 to 99
        }

        # Populate motmetrics accumulator
        for f_idx in [1, 2, 3]:
            gts = gt_frames.get(f_idx, [])
            preds = pred_frames.get(f_idx, [])

            g_ids = [g[0] for g in gts]
            p_ids = [p[0] for p in preds]

            # In motmetrics, box format is [x, y, w, h]
            g_boxes = [[g[1][0], g[1][1], g[1][2] - g[1][0], g[1][3] - g[1][1]] for g in gts]
            p_boxes = [[p[1][0], p[1][1], p[1][2] - p[1][0], p[1][3] - p[1][1]] for p in preds]

            # Compute IoU distance matrix for motmetrics
            dist = mm.distances.iou_matrix(g_boxes, p_boxes, max_iou=0.5)
            acc.update(g_ids, p_ids, dist)

        mh = mm.metrics.create()
        metrics_list = [
            "num_objects",
            "num_false_positives",
            "num_misses",
            "num_switches",
            "mota",
            "idf1",
        ]
        summary = mh.compute(
            acc,
            metrics=metrics_list,
            name="seq",
        )

        ref_mota = float(summary["mota"].iloc[0])
        ref_idf1 = float(summary["idf1"].iloc[0])
        ref_fp = int(summary["num_false_positives"].iloc[0])
        ref_fn = int(summary["num_misses"].iloc[0])
        ref_idsw = int(summary["num_switches"].iloc[0])

        custom_res = evaluate_mot_sequence(gt_frames, pred_frames, iou_thr=0.5)

        assert custom_res["total_fp"] == ref_fp
        assert custom_res["total_fn"] == ref_fn
        assert custom_res["total_idsw"] == ref_idsw
        assert custom_res["mota"] == pytest.approx(ref_mota, abs=1e-3)
        assert custom_res["idf1"] == pytest.approx(ref_idf1, abs=1e-3)

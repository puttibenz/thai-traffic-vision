"""Evaluation metrics calculation for Line Counting and Speed Estimation (Issue #31 / W07-6).

Provides:
- compute_counting_error: Total and per-class / per-direction counting error rates (%)
- compute_speed_errors: Speed MAE (km/h), RMSE (km/h), and error distribution metrics
"""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_counting_error(
    pred_counts: dict[str, dict[str, dict[str, int]]],
    gt_counts: dict[str, dict[str, dict[str, int]]],
) -> dict[str, Any]:
    """Calculate absolute and percentage counting errors between predicted and ground truth counts.

    Args:
        pred_counts: Nested dict: line_id -> direction -> class_name -> count
        gt_counts: Nested dict: line_id -> direction -> class_name -> count

    Returns:
        Dictionary with overall_error_pct, total_gt, total_pred, and detailed breakdown.
    """
    total_gt = 0
    total_pred = 0
    breakdown: dict[str, Any] = {}

    all_lines = sorted(list(set(pred_counts.keys()) | set(gt_counts.keys())))

    for lid in all_lines:
        breakdown[lid] = {}
        p_line = pred_counts.get(lid, {})
        g_line = gt_counts.get(lid, {})

        all_dirs = sorted(list(set(p_line.keys()) | set(g_line.keys())))
        for d in all_dirs:
            breakdown[lid][d] = {}
            p_dir = p_line.get(d, {})
            g_dir = g_line.get(d, {})

            all_cls = sorted(list(set(p_dir.keys()) | set(g_dir.keys())))
            dir_gt = 0
            dir_pred = 0

            for c in all_cls:
                c_gt = int(g_dir.get(c, 0))
                c_pred = int(p_dir.get(c, 0))
                diff = abs(c_pred - c_gt)
                err_pct = float((diff / max(c_gt, 1)) * 100.0)

                breakdown[lid][d][c] = {
                    "gt": c_gt,
                    "pred": c_pred,
                    "diff": diff,
                    "error_pct": err_pct,
                }
                dir_gt += c_gt
                dir_pred += c_pred

            total_gt += dir_gt
            total_pred += dir_pred
            breakdown[lid][d]["_total"] = {
                "gt": dir_gt,
                "pred": dir_pred,
                "diff": abs(dir_pred - dir_gt),
                "error_pct": float((abs(dir_pred - dir_gt) / max(dir_gt, 1)) * 100.0),
            }

    overall_diff = abs(total_pred - total_gt)
    overall_err_pct = float((overall_diff / max(total_gt, 1)) * 100.0)

    return {
        "overall_error_pct": overall_err_pct,
        "total_gt": total_gt,
        "total_pred": total_pred,
        "total_diff": overall_diff,
        "breakdown": breakdown,
    }


def compute_speed_errors(
    pred_speeds: dict[int, float],
    ref_speeds: dict[int, float],
) -> dict[str, float]:
    """Calculate speed evaluation metrics (MAE, RMSE, Max Error) in km/h.

    Args:
        pred_speeds: Dict of track_id -> estimated speed (km/h)
        ref_speeds: Dict of track_id -> reference speed (km/h)

    Returns:
        Dict with mae, rmse, max_error, mean_ref, mean_pred, and evaluated_tracks.
    """
    common_tids = sorted(list(set(pred_speeds.keys()) & set(ref_speeds.keys())))
    if not common_tids:
        return {
            "mae": 0.0,
            "rmse": 0.0,
            "max_error": 0.0,
            "mean_ref": 0.0,
            "mean_pred": 0.0,
            "evaluated_tracks": 0,
        }

    preds = np.array([pred_speeds[tid] for tid in common_tids], dtype=np.float64)
    refs = np.array([ref_speeds[tid] for tid in common_tids], dtype=np.float64)

    errors = np.abs(preds - refs)
    mae = float(np.mean(errors))
    rmse = float(np.sqrt(np.mean(errors**2)))
    max_err = float(np.max(errors))

    return {
        "mae": float(np.round(mae, 2)),
        "rmse": float(np.round(rmse, 2)),
        "max_error": float(np.round(max_err, 2)),
        "mean_ref": float(np.round(np.mean(refs), 2)),
        "mean_pred": float(np.round(np.mean(preds), 2)),
        "evaluated_tracks": len(common_tids),
    }

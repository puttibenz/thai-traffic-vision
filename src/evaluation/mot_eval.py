"""Multi-Object Tracking evaluation module (Issue #19 / W05-4).

Implements standard CLEAR MOT metrics (MOTA, FP, FN, IDSW) and Global ID metrics
(IDF1, IDP, IDR) with pure NumPy and SciPy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.core.geometry import iou_matrix


def load_mot_file(
    file_path: Path,
) -> dict[int, list[tuple[int, list[float], float, int]]]:
    """Load MOTChallenge formatted file: frame, id, x1, y1, w, h, conf, class_id, vis.

    Returns:
        Dict mapping frame_idx (1-based int) -> list of (track_id, [x1, y1, x2, y2], conf, class_id)
    """
    frames: dict[int, list[tuple[int, list[float], float, int]]] = {}
    if not file_path.exists():
        return frames

    with open(file_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                parts = line.strip().split()
            if len(parts) < 6:
                continue

            frame_id = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            x2 = x + w
            y2 = y + h
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            cls_id = int(float(parts[7])) if len(parts) > 7 else 0

            if frame_id not in frames:
                frames[frame_id] = []
            frames[frame_id].append((track_id, [x, y, x2, y2], conf, cls_id))

    return frames


def save_mot_file(
    file_path: Path,
    records: list[tuple[int, int, float, float, float, float, float, int]],
) -> None:
    """Save tracking records to MOTChallenge text file.

    Format: <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <class_id>, -1, -1
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for r in records:
            frame_id, trk_id, x1, y1, x2, y2, conf, cls_id = r
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            f.write(
                f"{frame_id},{trk_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.2f},{cls_id},-1,-1\n"
            )


def evaluate_mot_sequence(
    gt_frames: dict[int, list[tuple[int, list[float], float, int]]],
    pred_frames: dict[int, list[tuple[int, list[float], float, int]]],
    iou_thr: float = 0.5,
) -> dict[str, Any]:
    """Evaluate CLEAR MOT and Global ID metrics on a single video sequence.

    Args:
        gt_frames: Ground truth mapping frame -> [(gt_id, [x1, y1, x2, y2], ...)]
        pred_frames: Prediction mapping frame -> [(pred_id, [x1, y1, x2, y2], ...)]
        iou_thr: IoU threshold for valid spatial match (default 0.50).

    Returns:
        Structured dictionary of MOT metrics.
    """
    all_frames = sorted(set(gt_frames.keys()).union(pred_frames.keys()))

    total_gt = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0

    # Tracking identity mappings for ID Switches (CLEAR MOT standard):
    # Remembers last known prediction assigned to each GT ID across frames
    last_known_match: dict[int, int] = {}

    # Global tracking overlap matrix for IDF1 calculation (Global Bipartite Matching)
    all_gt_ids: set[int] = set()
    all_pred_ids: set[int] = set()
    global_overlap: dict[tuple[int, int], int] = {}
    gt_lengths: dict[int, int] = {}
    pred_lengths: dict[int, int] = {}

    for f_idx in all_frames:
        gts = gt_frames.get(f_idx, [])
        preds = pred_frames.get(f_idx, [])

        num_gt = len(gts)
        num_pred = len(preds)
        total_gt += num_gt

        for gid, _, _, _ in gts:
            all_gt_ids.add(gid)
            gt_lengths[gid] = gt_lengths.get(gid, 0) + 1

        for pid, _, _, _ in preds:
            all_pred_ids.add(pid)
            pred_lengths[pid] = pred_lengths.get(pid, 0) + 1

        if num_gt == 0:
            total_fp += num_pred
            continue

        if num_pred == 0:
            total_fn += num_gt
            continue

        gt_boxes = np.array([g[1] for g in gts], dtype=np.float32)
        pred_boxes = np.array([p[1] for p in preds], dtype=np.float32)
        gt_ids = [g[0] for g in gts]
        pred_ids = [p[0] for p in preds]

        # Calculate IoU matrix (G, P)
        ious = iou_matrix(gt_boxes, pred_boxes)

        # 1. Matching strategy: Maintain previous associations if still valid (IoU >= threshold)
        matches: list[tuple[int, int]] = []
        matched_gt_indices: set[int] = set()
        matched_pred_indices: set[int] = set()

        for g_i, gid in enumerate(gt_ids):
            if gid in last_known_match:
                prev_pid = last_known_match[gid]
                if prev_pid in pred_ids:
                    p_i = pred_ids.index(prev_pid)
                    if p_i not in matched_pred_indices and ious[g_i, p_i] >= iou_thr:
                        matches.append((g_i, p_i))
                        matched_gt_indices.add(g_i)
                        matched_pred_indices.add(p_i)

        # 2. Hungarian matching on remaining unmatched boxes
        unmatched_g_indices = [i for i in range(num_gt) if i not in matched_gt_indices]
        unmatched_p_indices = [i for i in range(num_pred) if i not in matched_pred_indices]

        if unmatched_g_indices and unmatched_p_indices:
            sub_ious = ious[np.ix_(unmatched_g_indices, unmatched_p_indices)]
            cost_matrix = 1.0 - sub_ious
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            for r, c in zip(row_ind, col_ind, strict=False):
                if sub_ious[r, c] >= iou_thr:
                    orig_g = unmatched_g_indices[r]
                    orig_p = unmatched_p_indices[c]
                    matches.append((orig_g, orig_p))
                    matched_gt_indices.add(orig_g)
                    matched_pred_indices.add(orig_p)

        # 3. Compute frame errors and check ID switches
        for g_i, p_i in matches:
            gid = gt_ids[g_i]
            pid = pred_ids[p_i]

            # Record overlap for IDF1
            pair = (gid, pid)
            global_overlap[pair] = global_overlap.get(pair, 0) + 1

            # Check ID switch: previously tracked GT ID reassigned to a different pred ID
            if gid in last_known_match and last_known_match[gid] != pid:
                total_idsw += 1

            last_known_match[gid] = pid

        frame_fp = num_pred - len(matched_pred_indices)
        frame_fn = num_gt - len(matched_gt_indices)
        total_fp += frame_fp
        total_fn += frame_fn

    # 4. Compute CLEAR MOT metrics
    # MOTA = 1 - (FN + FP + IDSW) / Total_GT
    mota = 1.0 - (total_fn + total_fp + total_idsw) / max(1, total_gt)

    # 5. Compute Global IDF1 metrics (Ristani et al. 2016)
    # Solve global maximum bipartite matching between all GT IDs and all Pred IDs
    gt_list = sorted(all_gt_ids)
    pred_list = sorted(all_pred_ids)

    if gt_list and pred_list:
        overlap_matrix = np.zeros((len(gt_list), len(pred_list)), dtype=np.float32)
        gt_idx = {gid: i for i, gid in enumerate(gt_list)}
        pred_idx = {pid: j for j, pid in enumerate(pred_list)}
        for (gid, pid), count in global_overlap.items():
            if gid in gt_idx and pid in pred_idx:
                overlap_matrix[gt_idx[gid], pred_idx[pid]] = float(count)

        # Cost matrix = -overlap for maximum weight matching
        row_ind, col_ind = linear_sum_assignment(-overlap_matrix)
        idtp = float(np.sum(overlap_matrix[row_ind, col_ind]))
    else:
        idtp = 0.0

    idfp = sum(pred_lengths.values()) - idtp
    idfn = sum(gt_lengths.values()) - idtp

    idp = idtp / max(1.0, idtp + idfp)
    idr = idtp / max(1.0, idtp + idfn)
    idf1 = (2.0 * idtp) / max(1.0, 2.0 * idtp + idfp + idfn)

    return {
        "num_frames": len(all_frames),
        "total_gt": total_gt,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "total_idsw": total_idsw,
        "mota": float(round(mota, 4)),
        "idf1": float(round(idf1, 4)),
        "idp": float(round(idp, 4)),
        "idr": float(round(idr, 4)),
        "idtp": int(idtp),
        "idfp": int(idfp),
        "idfn": int(idfn),
    }

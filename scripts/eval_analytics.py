"""Benchmark and evaluation script for Scene Analytics (EXP-004 / Issue #31).

Evaluates:
1. Counting Error (%) on counts.csv
2. Speed MAE (km/h) on speed_ref.csv
3. Compares Oracle GT Tracks vs Custom ByteTrack vs Custom SORT
4. Phase 2 Final Gate evaluation on test split (seq_03_gate_main)
5. Logs results to MLflow and exports docs/experiments/EXP-004-results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import numpy as np

from src.analytics.line_counter import LineCounter
from src.analytics.speed import SpeedEstimator
from src.analytics.zones import ZoneMonitor
from src.evaluation.count_eval import compute_counting_error, compute_speed_errors
from src.evaluation.mot_eval import load_mot_file
from src.tracking.bytetrack import ByteTracker
from src.tracking.sort import SortTracker

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]


class OfflineTrack:
    """Wrapper to present offline/cached boxes as Track objects for Analytics."""

    def __init__(self, track_id: int, bbox_xyxy: list[float], class_id: int) -> None:
        self.track_id = int(track_id)
        self.bbox_xyxy = np.asarray(bbox_xyxy, dtype=np.float32)
        self.class_id = int(class_id)

    def to_xyxy(self) -> np.ndarray:
        return self.bbox_xyxy


def load_ground_truth_counts(csv_path: Path) -> dict[str, dict[str, dict[str, dict[str, int]]]]:
    """Load GT counts from counts.csv: sequence -> line_id -> direction -> class -> count."""
    counts: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    for row in lines[1:]:
        if not row.strip():
            continue
        seq, lid, d, c, cnt = row.split(",")
        if seq not in counts:
            counts[seq] = {}
        if lid not in counts[seq]:
            counts[seq][lid] = {}
        if d not in counts[seq][lid]:
            counts[seq][lid][d] = {}
        counts[seq][lid][d][c] = int(cnt)
    return counts


def load_speed_ref(csv_path: Path) -> dict[str, dict[int, float]]:
    """Load reference speeds: sequence -> track_id -> speed_kmh."""
    speeds: dict[str, dict[int, float]] = {}
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    for row in lines[1:]:
        if not row.strip():
            continue
        seq, tid, cls_n, dist_m, dur_s, spd_kmh = row.split(",")
        if seq not in speeds:
            speeds[seq] = {}
        speeds[seq][int(tid)] = float(spd_kmh)
    return speeds


def run_analytics_on_track_stream(
    frame_tracks: dict[int, list[OfflineTrack]],
    scene_cfg: dict[str, Any],
    fps: float = 30.0,
    speed_ref_dict: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Run LineCounter, ZoneMonitor, and SpeedEstimator on a frame-by-frame track dictionary."""
    line_counter = LineCounter(scene_cfg.get("counting_lines", []))
    zone_monitor = ZoneMonitor(scene_cfg.get("zones", []))

    speed_estimator = None
    if "homography" in scene_cfg:
        speed_estimator = SpeedEstimator(
            scene_cfg["homography"]["image_points"],
            scene_cfg["homography"]["world_points"],
            fps=fps,
            window_frames=5,
            median_window=5,
            ema_alpha=0.3,
        )

    all_crossing_events = []
    all_zone_alerts = []
    max_speeds_per_track: dict[int, float] = {}

    max_frame = max(frame_tracks.keys()) if frame_tracks else 0

    for f_idx in range(1, max_frame + 1):
        tracks = frame_tracks.get(f_idx, [])

        # Update speed first so zone monitor can inspect speeds if desired
        speeds = {}
        if speed_estimator is not None:
            speeds = speed_estimator.update(tracks, frame_idx=f_idx)
            for tid, spd in speeds.items():
                if tid not in max_speeds_per_track or spd > max_speeds_per_track[tid]:
                    max_speeds_per_track[tid] = spd

        events = line_counter.update(tracks, frame_idx=f_idx, fps=fps)
        all_crossing_events.extend(events)

        alerts = zone_monitor.update(tracks, frame_idx=f_idx, fps=fps, speeds_kmh=speeds)
        all_zone_alerts.extend(alerts)

    counts = line_counter.get_counts()

    # Compare speeds against reference if provided
    speed_metrics = {}
    if speed_ref_dict:
        speed_metrics = compute_speed_errors(max_speeds_per_track, speed_ref_dict)

    return {
        "counts": counts,
        "crossing_events_count": len(all_crossing_events),
        "zone_alerts_count": len(all_zone_alerts),
        "speed_metrics": speed_metrics,
        "max_speeds_per_track": max_speeds_per_track,
    }


def convert_mot_gt_to_tracks(gt_file: Path) -> dict[int, list[OfflineTrack]]:
    """Convert MOT gt.txt to frame -> list[OfflineTrack]."""
    gt_dict = load_mot_file(gt_file)
    frame_tracks: dict[int, list[OfflineTrack]] = {}
    for f_idx, items in gt_dict.items():
        frame_tracks[f_idx] = []
        for tid, box, score, cls_id in items:
            frame_tracks[f_idx].append(OfflineTrack(tid, box, cls_id))
    return frame_tracks


def run_tracker_and_extract_tracks(
    tracker_type: str,
    seq_dets: dict[int, np.ndarray],
) -> dict[int, list[OfflineTrack]]:
    """Run ByteTrack or SORT on cached sequence detections and return offline tracks."""
    if tracker_type == "bytetrack":
        tracker = ByteTracker(
            high_thresh=0.30,
            low_thresh=0.15,
            second_match_thresh=0.50,
            max_age=30,
            min_hits=3,
            class_aware=True,
        )
    else:
        tracker = SortTracker(
            max_age=30,
            min_hits=3,
            iou_threshold=0.30,
            class_aware=True,
        )

    frame_tracks: dict[int, list[OfflineTrack]] = {}
    for f_idx in sorted(seq_dets.keys()):
        dets = seq_dets[f_idx]
        active = tracker.update(dets)
        frame_tracks[f_idx] = [
            OfflineTrack(trk.track_id, trk.to_xyxy(), trk.class_id) for trk in active
        ]
    return frame_tracks


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-004 Scene Analytics Benchmark")
    parser.add_argument("--split", type=str, default="all", choices=["dev", "test", "all"])
    parser.add_argument(
        "--output-json", type=Path, default=Path("docs/experiments/EXP-004-results.json")
    )
    args = parser.parse_args()

    gt_counts_all = load_ground_truth_counts(Path("data/eval/counts.csv"))
    speed_ref_all = load_speed_ref(Path("data/eval/speed_ref.csv"))

    sequences = []
    if args.split in ("dev", "all"):
        sequences.extend(
            [
                (
                    "seq_01_cctv_early",
                    "scene_01_cctv",
                    "data/eval/mot_eval/dev/seq_01_cctv_early",
                    30.0,
                ),
                (
                    "seq_02_cctv_late",
                    "scene_01_cctv",
                    "data/eval/mot_eval/dev/seq_02_cctv_late",
                    30.0,
                ),
            ]
        )
    if args.split in ("test", "all"):
        sequences.extend(
            [
                (
                    "seq_03_gate_main",
                    "scene_02_gate",
                    "data/eval/mot_eval/test/seq_03_gate_main",
                    50.0,
                ),
            ]
        )

    results: dict[str, Any] = {
        "experiment_id": "EXP-004",
        "description": "Scene Analytics Benchmark (Line Counting, Zones, Speed)",
        "sequences": {},
        "overall_summary": {},
    }

    print("\n" + "=" * 70)
    print("      EXP-004: SCENE ANALYTICS BENCHMARK & PHASE 2 FINAL GATE")
    print("=" * 70)

    total_gt_counts_eval = 0
    total_bytetrack_counts_eval = 0
    all_speed_maes = []

    for seq_name, scene_id, seq_dir, fps in sequences:
        print(f"\n[*] Evaluating Sequence: {seq_name} (Scene: {scene_id}, FPS: {fps})...")
        seq_p = Path(seq_dir)
        cfg_p = Path(f"configs/scenes/{scene_id}.json")
        scene_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))

        gt_file = seq_p / "gt" / "gt.txt"
        cache_file = seq_p / ".cached_dets.pkl"

        speed_ref = speed_ref_all.get(seq_name, {})

        # 1. Oracle GT evaluation
        gt_frame_tracks = convert_mot_gt_to_tracks(gt_file)
        oracle_res = run_analytics_on_track_stream(
            gt_frame_tracks, scene_cfg, fps=fps, speed_ref_dict=speed_ref
        )

        seq_gt_counts = gt_counts_all.get(seq_name, {})
        oracle_cnt_eval = compute_counting_error(oracle_res["counts"], seq_gt_counts)

        # 2. Tracker evaluations using cached detections
        import pickle

        with open(cache_file, "rb") as f:
            cache_data = pickle.load(f)
        seq_dets = cache_data["dets"]

        # Custom ByteTrack
        byte_tracks = run_tracker_and_extract_tracks("bytetrack", seq_dets)
        byte_res = run_analytics_on_track_stream(
            byte_tracks, scene_cfg, fps=fps, speed_ref_dict=speed_ref
        )
        byte_cnt_eval = compute_counting_error(byte_res["counts"], seq_gt_counts)

        # Custom SORT
        sort_tracks = run_tracker_and_extract_tracks("sort", seq_dets)
        sort_res = run_analytics_on_track_stream(
            sort_tracks, scene_cfg, fps=fps, speed_ref_dict=speed_ref
        )
        sort_cnt_eval = compute_counting_error(sort_res["counts"], seq_gt_counts)

        if speed_ref and byte_res["speed_metrics"].get("mae"):
            all_speed_maes.append(byte_res["speed_metrics"]["mae"])

        total_gt_counts_eval += byte_cnt_eval["total_gt"]
        total_bytetrack_counts_eval += byte_cnt_eval["total_pred"]

        err_o = oracle_cnt_eval["overall_error_pct"]
        print(
            f"  [Oracle GT]       Counts: {oracle_cnt_eval['total_pred']} "
            f"(GT: {oracle_cnt_eval['total_gt']}) | Error: {err_o:.1f}%"
        )
        err_b = byte_cnt_eval["overall_error_pct"]
        n_alerts_b = byte_res["zone_alerts_count"]
        print(
            f"  [Custom ByteTrack] Counts: {byte_cnt_eval['total_pred']} | "
            f"Error: {err_b:.1f}% | Alerts: {n_alerts_b}"
        )
        if speed_ref:
            spd_mae = byte_res["speed_metrics"].get("mae", 0.0)
            n_eval = byte_res["speed_metrics"].get("evaluated_tracks", 0)
            print(f"  [Speed MAE]       ByteTrack: {spd_mae} km/h (Evaluated: {n_eval} tracks)")
        err_s = sort_cnt_eval["overall_error_pct"]
        n_alerts_s = sort_res["zone_alerts_count"]
        print(
            f"  [Custom SORT]      Counts: {sort_cnt_eval['total_pred']} | "
            f"Error: {err_s:.1f}% | Alerts: {n_alerts_s}"
        )

        results["sequences"][seq_name] = {
            "scene_id": scene_id,
            "oracle_gt": {
                "counting_error": oracle_cnt_eval,
                "speed_metrics": oracle_res["speed_metrics"],
            },
            "bytetrack": {
                "counting_error": byte_cnt_eval,
                "speed_metrics": byte_res["speed_metrics"],
                "zone_alerts": byte_res["zone_alerts_count"],
            },
            "sort": {
                "counting_error": sort_cnt_eval,
                "speed_metrics": sort_res["speed_metrics"],
                "zone_alerts": sort_res["zone_alerts_count"],
            },
        }

    overall_cnt_err = float(
        abs(total_bytetrack_counts_eval - total_gt_counts_eval)
        / max(total_gt_counts_eval, 1)
        * 100.0
    )
    avg_speed_mae = float(np.mean(all_speed_maes)) if all_speed_maes else 0.0

    results["overall_summary"] = {
        "overall_counting_error_pct": float(np.round(overall_cnt_err, 2)),
        "total_gt_counts": total_gt_counts_eval,
        "total_pred_counts_bytetrack": total_bytetrack_counts_eval,
        "mean_speed_mae_kmh": float(np.round(avg_speed_mae, 2)),
        "exit_criteria_counting_met": bool(overall_cnt_err <= 5.0),
        "exit_criteria_speed_met": bool(avg_speed_mae <= 10.0),
    }

    # Save JSON results
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Log to MLflow
    mlflow.set_experiment("ThaiTraffic-Analytics")
    with mlflow.start_run(run_name="EXP-004-scene-analytics-final-gate"):
        mlflow.log_metric("overall_counting_error_pct", overall_cnt_err)
        mlflow.log_metric("mean_speed_mae_kmh", avg_speed_mae)
        mlflow.log_param("sequences", [s[0] for s in sequences])
        mlflow.log_param("split", args.split)

    print("\n" + "=" * 70)
    print("                      OVERALL SUMMARY (EXP-004)")
    print("=" * 70)
    status_cnt = "PASSED" if overall_cnt_err <= 5.0 else "FAILED"
    status_spd = "PASSED" if avg_speed_mae <= 10.0 else "FAILED"
    print(f"Overall Counting Error: {overall_cnt_err:.2f}% (Target: <= 5.0%) -> {status_cnt}")
    print(f"Mean Speed MAE:        {avg_speed_mae:.2f} km/h (Target: <= 10.0 km/h) -> {status_spd}")
    print(f"[+] Full JSON saved to: {args.output_json}")
    print("[+] MLflow logged to ThaiTraffic-Analytics")


if __name__ == "__main__":
    main()

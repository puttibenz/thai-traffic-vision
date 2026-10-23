"""Evaluation and benchmark script for MOT tracking on Thai traffic splits (Issue #19 / W05-4).

Evaluates Custom SortTracker against Baseline on mot_eval sequences:
- Metrics: MOTA, IDF1, IDSW, FP, FN, IDP, IDR
- Throughput: Tracker-only FPS & Latency (ms), and End-to-End Pipeline FPS
- MLflow tracking and JSON export for EXP-003
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

from src.core.geometry import batched_nms
from src.evaluation.mot_eval import evaluate_mot_sequence, load_mot_file
from src.tracking.sort import SortTracker

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]


def run_sort_tracker_on_sequence(
    detector: YOLO,
    img_dir: Path,
    tracker_cfg: dict[str, Any],
    conf_thr: float = 0.25,
    nms_iou_thr: float = 0.65,
    imgsz: int = 640,
    device: str = "cuda:0",
) -> tuple[dict[int, list[tuple[int, list[float], float, int]]], dict[str, float]]:
    """Run detector + Custom SortTracker on image frames."""
    image_files = sorted(img_dir.glob("*.jpg"))
    if not image_files:
        return {}, {"tracker_fps": 0.0, "total_fps": 0.0}

    tracker = SortTracker(
        max_age=tracker_cfg.get("max_age", 30),
        min_hits=tracker_cfg.get("min_hits", 3),
        iou_threshold=tracker_cfg.get("iou_threshold", 0.3),
        class_aware=tracker_cfg.get("class_aware", True),
    )
    tracker.reset()

    pred_frames: dict[int, list[tuple[int, list[float], float, int]]] = {}

    total_start = time.perf_counter()
    tracker_times: list[float] = []

    for f_idx, img_p in enumerate(tqdm(image_files, desc="Running Custom SORT"), start=1):
        # 1. Run detection
        results = detector.predict(
            source=str(img_p),
            conf=conf_thr,
            iou=0.99,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )

        boxes_list = []
        scores_list = []
        classes_list = []

        for box in results[0].boxes:
            c = int(box.cls.item())
            if 0 <= c < len(TARGET_CLASSES):
                boxes_list.append(box.xyxy[0].cpu().numpy().tolist())
                scores_list.append(float(box.conf.item()))
                classes_list.append(c)

        if boxes_list:
            b_arr = np.array(boxes_list, dtype=np.float32)
            s_arr = np.array(scores_list, dtype=np.float32)
            c_arr = np.array(classes_list, dtype=np.int64)
            keep_idx = batched_nms(b_arr, s_arr, c_arr, iou_thr=nms_iou_thr)
            dets_arr = np.column_stack([b_arr[keep_idx], s_arr[keep_idx], c_arr[keep_idx]])
        else:
            dets_arr = np.zeros((0, 6), dtype=np.float32)

        # 2. Update Custom SORT Tracker
        t0 = time.perf_counter()
        tracks = tracker.update(dets_arr)
        t_cost = time.perf_counter() - t0
        tracker_times.append(t_cost)

        pred_frames[f_idx] = []
        for trk in tracks:
            pred_frames[f_idx].append(
                (
                    trk.track_id,
                    trk.to_xyxy().tolist(),
                    trk.score,
                    trk.class_id,
                )
            )

    total_time = time.perf_counter() - total_start
    num_frames = len(image_files)

    avg_tracker_time = np.mean(tracker_times) if tracker_times else 1e-4
    tracker_fps = 1.0 / avg_tracker_time
    total_fps = num_frames / total_time

    speed_metrics = {
        "tracker_fps": round(float(tracker_fps), 1),
        "tracker_latency_ms": round(float(avg_tracker_time * 1000.0), 2),
        "pipeline_fps": round(float(total_fps), 1),
    }

    return pred_frames, speed_metrics


def evaluate_mot_split(
    detector_path: str,
    mot_split_dir: Path,
    tracker_cfg: dict[str, Any],
    conf_thr: float = 0.25,
    nms_iou_thr: float = 0.65,
    imgsz: int = 640,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Evaluate Custom SORT on all sequences in a split."""
    seq_dirs = [
        d
        for d in sorted(mot_split_dir.iterdir())
        if d.is_dir() and (d / "gt" / "gt.txt").exists()
    ]
    if not seq_dirs:
        raise FileNotFoundError(f"No valid sequences with gt/gt.txt found in {mot_split_dir}")

    print(f"[*] Evaluating on {len(seq_dirs)} sequences from {mot_split_dir.name}...")
    detector = YOLO(detector_path)

    results_by_seq: dict[str, Any] = {}
    total_gt = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    total_frames = 0
    total_idtp = 0
    total_pred_objs = 0

    tracker_fps_list = []
    pipe_fps_list = []

    for seq_p in seq_dirs:
        seq_name = seq_p.name
        img_dir = seq_p / "img1"
        gt_file = seq_p / "gt" / "gt.txt"

        gt_frames = load_mot_file(gt_file)
        pred_frames, speed = run_sort_tracker_on_sequence(
            detector=detector,
            img_dir=img_dir,
            tracker_cfg=tracker_cfg,
            conf_thr=conf_thr,
            nms_iou_thr=nms_iou_thr,
            imgsz=imgsz,
            device=device,
        )

        seq_metrics = evaluate_mot_sequence(gt_frames, pred_frames, iou_thr=0.5)
        seq_metrics["speed"] = speed
        results_by_seq[seq_name] = seq_metrics

        total_gt += seq_metrics["total_gt"]
        total_fp += seq_metrics["total_fp"]
        total_fn += seq_metrics["total_fn"]
        total_idsw += seq_metrics["total_idsw"]
        total_frames += seq_metrics["num_frames"]
        total_idtp += seq_metrics["idtp"]
        total_pred_objs += seq_metrics["idtp"] + seq_metrics["idfp"]

        tracker_fps_list.append(speed["tracker_fps"])
        pipe_fps_list.append(speed["pipeline_fps"])

    # Aggregate overall metrics across split
    overall_mota = 1.0 - (total_fn + total_fp + total_idsw) / max(1, total_gt)
    overall_idfp = total_pred_objs - total_idtp
    overall_idfn = total_gt - total_idtp
    overall_idf1 = (2.0 * total_idtp) / max(1.0, 2.0 * total_idtp + overall_idfp + overall_idfn)
    overall_idp = total_idtp / max(1.0, total_idtp + overall_idfp)
    overall_idr = total_idtp / max(1.0, total_idtp + overall_idfn)

    summary = {
        "split": mot_split_dir.name,
        "detector_model": detector_path,
        "num_sequences": len(seq_dirs),
        "total_frames": total_frames,
        "total_gt": total_gt,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "total_idsw": total_idsw,
        "overall_mota": round(float(overall_mota), 4),
        "overall_idf1": round(float(overall_idf1), 4),
        "overall_idp": round(float(overall_idp), 4),
        "overall_idr": round(float(overall_idr), 4),
        "mean_tracker_fps": round(float(np.mean(tracker_fps_list)), 1),
        "mean_pipeline_fps": round(float(np.mean(pipe_fps_list)), 1),
        "sequences": results_by_seq,
    }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SORT tracker on mot_eval dataset")
    parser.add_argument(
        "--detector",
        type=str,
        default="models/yolo11s_thai_v2.pt",
        help="Path to trained YOLO detector weights",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/eval/mot_eval"),
        help="Base directory for mot_eval dataset",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        choices=["dev", "test"],
        help="Split to evaluate on",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Detector confidence threshold")
    parser.add_argument("--nms-iou", type=float, default=0.65, help="NMS IoU threshold")
    parser.add_argument("--max-age", type=int, default=30, help="SORT tracker max age")
    parser.add_argument("--min-hits", type=int, default=3, help="SORT tracker min hits")
    parser.add_argument("--iou-thr", type=float, default=0.3, help="SORT tracker association IoU")
    parser.add_argument(
        "--class-agnostic",
        action="store_true",
        help="Disable class-aware association",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("docs/experiments/EXP-003-mot-dev-results.json"),
        help="Output path for evaluation JSON report",
    )
    args = parser.parse_args()

    split_dir = args.data_dir / args.split
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    tracker_cfg = {
        "max_age": args.max_age,
        "min_hits": args.min_hits,
        "iou_threshold": args.iou_thr,
        "class_aware": not args.class_agnostic,
    }

    summary = evaluate_mot_split(
        detector_path=args.detector,
        mot_split_dir=split_dir,
        tracker_cfg=tracker_cfg,
        conf_thr=args.conf,
        nms_iou_thr=args.nms_iou,
        device=device,
    )

    # Pretty Print Table
    print("\n" + "=" * 80)
    print(f"       MOT BENCHMARK REPORT (Split: {args.split.upper()} — Custom SORT)")
    print("=" * 80)
    print(f"Overall MOTA : {summary['overall_mota']:.4f}")
    print(
        f"Overall IDF1 : {summary['overall_idf1']:.4f} "
        f"(IDP: {summary['overall_idp']:.4f}, IDR: {summary['overall_idr']:.4f})"
    )
    print(
        f"Total Errors : IDSW={summary['total_idsw']}, "
        f"FP={summary['total_fp']}, FN={summary['total_fn']} "
        f"(GT Total={summary['total_gt']})"
    )
    print(
        f"Speed Metrics: Tracker FPS={summary['mean_tracker_fps']} "
        f"(Pipeline End-to-End FPS={summary['mean_pipeline_fps']})"
    )
    print("-" * 80)
    for seq_name, s_met in summary["sequences"].items():
        print(
            f"[{seq_name}] MOTA: {s_met['mota']:.4f} | IDF1: {s_met['idf1']:.4f} | "
            f"IDSW: {s_met['total_idsw']} | Tracker: {s_met['speed']['tracker_fps']} fps"
        )
    print("=" * 80)

    # Save JSON report
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[+] Saved evaluation report to: {args.output_json}")

    # Log to MLflow
    mlflow.set_experiment("ThaiTraffic-Tracking")
    with mlflow.start_run(run_name=f"sort-{args.split}-eval"):
        mlflow.log_param("tracker", "Custom-SORT")
        mlflow.log_param("detector", args.detector)
        mlflow.log_param("split", args.split)
        mlflow.log_param("max_age", args.max_age)
        mlflow.log_param("min_hits", args.min_hits)
        mlflow.log_param("iou_threshold", args.iou_thr)
        mlflow.log_param("class_aware", not args.class_agnostic)
        mlflow.log_metric("overall_mota", summary["overall_mota"])
        mlflow.log_metric("overall_idf1", summary["overall_idf1"])
        mlflow.log_metric("total_idsw", summary["total_idsw"])
        mlflow.log_metric("tracker_fps", summary["mean_tracker_fps"])
        mlflow.log_metric("pipeline_fps", summary["mean_pipeline_fps"])


if __name__ == "__main__":
    main()

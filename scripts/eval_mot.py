"""Evaluation and benchmark script for MOT tracking on Thai traffic splits.

Covers Issue #19 / W05-4 and Issue #23 / W06-3.

Evaluates and compares:
1. Custom SortTracker (Single-stage association)
2. Custom ByteTracker (Two-stage association)
3. Ultralytics ByteTracker (Reference parity)

Metrics measured:
- MOTA, IDF1, IDSW, FP, FN, IDP, IDR
- Tracker-only FPS & Latency (ms), and End-to-End Pipeline FPS
- MLflow tracking and JSON export for EXP-003
"""

from __future__ import annotations

import argparse
import json
import pickle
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
from src.tracking.bytetrack import ByteTracker
from src.tracking.sort import SortTracker

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]


def extract_sequence_detections(
    detector: YOLO,
    image_files: list[Path],
    cache_path: Path | None = None,
    conf_thr: float = 0.05,
    nms_iou_thr: float = 0.65,
    imgsz: int = 640,
    device: str = "cuda:0",
    detector_model_path: str = "",
) -> tuple[dict[int, np.ndarray], float]:
    """Run detector once over all sequence frames and cache detections to disk/memory."""
    if cache_path is not None and cache_path.exists():
        try:
            with open(cache_path, "rb") as f:
                data = pickle.load(f)
            meta = data.get("meta")
            if meta is not None:
                matches = (
                    meta.get("detector") == str(detector_model_path)
                    and abs(meta.get("conf_thr", 0.0) - conf_thr) < 1e-4
                    and abs(meta.get("nms_iou_thr", 0.0) - nms_iou_thr) < 1e-4
                    and meta.get("imgsz") == imgsz
                    and len(data.get("dets", {})) == len(image_files)
                )
                if matches:
                    print(f"[+] Loading verified cached detections from: {cache_path.name}")
                    return data["dets"], data["det_time"]
                print(
                    f"[!] Cached detections in {cache_path.name} mismatch config. Re-extracting..."
                )
            else:
                print(f"[+] Loading legacy cached detections from: {cache_path.name}")
                return data["dets"], data["det_time"]
        except Exception as e:
            print(f"[!] Failed to read cache {cache_path.name}: {e}. Re-extracting...")

    seq_dets: dict[int, np.ndarray] = {}
    det_start = time.perf_counter()

    for f_idx, img_p in enumerate(
        tqdm(image_files, desc="Extracting Detections", leave=False), start=1
    ):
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

        seq_dets[f_idx] = dets_arr

    total_det_time = time.perf_counter() - det_start

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(
                {
                    "dets": seq_dets,
                    "det_time": total_det_time,
                    "meta": {
                        "detector": str(detector_model_path),
                        "conf_thr": float(conf_thr),
                        "nms_iou_thr": float(nms_iou_thr),
                        "imgsz": int(imgsz),
                        "num_frames": len(image_files),
                    },
                },
                f,
            )
        print(f"[+] Saved detection cache with metadata to: {cache_path.name}")

    return seq_dets, total_det_time


def run_sort_on_detections(
    seq_dets: dict[int, np.ndarray],
    conf_thr: float = 0.25,
    max_age: int = 30,
    min_hits: int = 3,
    iou_threshold: float = 0.30,
    class_aware: bool = True,
) -> tuple[dict[int, list[tuple[int, list[float], float, int]]], float]:
    """Run Custom SORT on cached detections."""
    tracker = SortTracker(
        max_age=max_age,
        min_hits=min_hits,
        iou_threshold=iou_threshold,
        class_aware=class_aware,
    )
    tracker.reset()

    pred_frames: dict[int, list[tuple[int, list[float], float, int]]] = {}
    t_start = time.perf_counter()

    for f_idx, dets in seq_dets.items():
        if len(dets) > 0:
            mask = dets[:, 4] >= conf_thr
            sort_dets = dets[mask]
        else:
            sort_dets = np.zeros((0, 6), dtype=np.float32)

        tracks = tracker.update(sort_dets)
        pred_frames[f_idx] = [
            (trk.track_id, trk.to_xyxy().tolist(), trk.score, trk.class_id) for trk in tracks
        ]

    total_tracker_time = time.perf_counter() - t_start
    return pred_frames, total_tracker_time


def run_bytetrack_on_detections(
    seq_dets: dict[int, np.ndarray],
    high_thresh: float = 0.25,
    low_thresh: float = 0.10,
    new_track_thresh: float | None = None,
    match_thresh: float = 0.30,
    second_match_thresh: float = 0.50,
    max_age: int = 30,
    min_hits: int = 3,
    class_aware: bool = True,
    fuse_score: bool = True,
) -> tuple[dict[int, list[tuple[int, list[float], float, int]]], float]:
    """Run Custom ByteTrack on cached detections."""
    tracker = ByteTracker(
        high_thresh=high_thresh,
        low_thresh=low_thresh,
        new_track_thresh=new_track_thresh,
        match_thresh=match_thresh,
        second_match_thresh=second_match_thresh,
        max_age=max_age,
        min_hits=min_hits,
        class_aware=class_aware,
        fuse_score=fuse_score,
    )
    tracker.reset()

    pred_frames: dict[int, list[tuple[int, list[float], float, int]]] = {}
    t_start = time.perf_counter()

    for f_idx, dets in seq_dets.items():
        tracks = tracker.update(dets)
        pred_frames[f_idx] = [
            (trk.track_id, trk.to_xyxy().tolist(), trk.score, trk.class_id) for trk in tracks
        ]

    total_tracker_time = time.perf_counter() - t_start
    return pred_frames, total_tracker_time


def run_ultralytics_on_sequence(
    detector: YOLO,
    image_files: list[Path],
    conf_thr: float = 0.10,
    nms_iou_thr: float = 0.65,
    imgsz: int = 640,
    device: str = "cuda:0",
) -> tuple[dict[int, list[tuple[int, list[float], float, int]]], float, float]:
    """Run Ultralytics ByteTrack on video frames."""
    if getattr(detector, "predictor", None) is not None and hasattr(detector.predictor, "trackers"):
        detector.predictor.trackers[0].reset()

    pred_frames: dict[int, list[tuple[int, list[float], float, int]]] = {}
    t_start = time.perf_counter()
    tracker_only_times: list[float] = []

    for f_idx, img_p in enumerate(
        tqdm(image_files, desc="Running Ultralytics", leave=False), start=1
    ):
        results = detector.track(
            source=str(img_p),
            conf=conf_thr,
            iou=nms_iou_thr,
            tracker="bytetrack.yaml",
            persist=True,
            device=device,
            verbose=False,
        )

        pred_frames[f_idx] = []
        if results and results[0].boxes and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            scores = results[0].boxes.conf.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy().astype(int)

            for b, tid, s, c in zip(boxes, track_ids, scores, classes, strict=False):
                if 0 <= c < len(TARGET_CLASSES):
                    pred_frames[f_idx].append((int(tid), b.tolist(), float(s), int(c)))

        if hasattr(results[0], "speed") and "inference" in results[0].speed:
            tracker_only_times.append(results[0].speed.get("postprocess", 1.0) / 1000.0)

    total_time = time.perf_counter() - t_start
    tracker_only_time = sum(tracker_only_times) if tracker_only_times else total_time * 0.15
    return pred_frames, tracker_only_time, total_time


def evaluate_tracker_predictions(
    seq_dirs: list[Path],
    pred_frames_by_seq: dict[str, dict[int, list[tuple[int, list[float], float, int]]]],
    speed_by_seq: dict[str, dict[str, float]],
    tracker_name: str,
    split_name: str,
    detector_model: str,
) -> dict[str, Any]:
    """Calculate CLEAR MOT metrics and aggregate across split."""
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
        gt_file = seq_p / "gt" / "gt.txt"
        gt_frames = load_mot_file(gt_file)
        pred_frames = pred_frames_by_seq[seq_name]
        speed = speed_by_seq[seq_name]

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

    overall_mota = 1.0 - (total_fn + total_fp + total_idsw) / max(1, total_gt)
    overall_idfp = total_pred_objs - total_idtp
    overall_idfn = total_gt - total_idtp
    overall_idf1 = (2.0 * total_idtp) / max(1.0, 2.0 * total_idtp + overall_idfp + overall_idfn)
    overall_idp = total_idtp / max(1.0, total_idtp + overall_idfp)
    overall_idr = total_idtp / max(1.0, total_idtp + overall_idfn)

    return {
        "tracker": tracker_name,
        "split": split_name,
        "detector_model": detector_model,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and compare MOT trackers")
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
    parser.add_argument(
        "--tracker",
        type=str,
        default="all",
        choices=["all", "sort", "bytetrack", "ultralytics"],
        help="Tracker algorithm to evaluate",
    )
    parser.add_argument("--high-thr", type=float, default=0.30, help="High confidence threshold")
    parser.add_argument("--low-thr", type=float, default=0.15, help="Low confidence threshold")
    parser.add_argument("--new-track-thr", type=float, default=None, help="New track threshold")
    parser.add_argument("--nms-iou", type=float, default=0.65, help="NMS IoU threshold")
    parser.add_argument("--max-age", type=int, default=30, help="Max age for unobserved tracks")
    parser.add_argument("--min-hits", type=int, default=3, help="Min hits for track confirmation")
    parser.add_argument("--match-thr", type=float, default=0.30, help="Stage 1 match threshold")
    parser.add_argument(
        "--second-match-thr", type=float, default=0.50, help="Stage 2 match threshold"
    )
    parser.add_argument(
        "--no-fuse-score", action="store_true", help="Disable score fusion in ByteTrack"
    )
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

    seq_dirs = [
        d for d in sorted(split_dir.iterdir()) if d.is_dir() and (d / "gt" / "gt.txt").exists()
    ]
    if not seq_dirs:
        raise FileNotFoundError(f"No valid sequences with gt/gt.txt found in {split_dir}")

    print(f"[*] Starting MOT Benchmark on {len(seq_dirs)} sequences from split '{args.split}'...")
    print(f"[*] Target Hardware: {device} | Detector: {args.detector}")

    detector = YOLO(args.detector)

    # 1. Extract/Load cached detections for each sequence
    cached_dets: dict[str, dict[int, np.ndarray]] = {}
    det_times: dict[str, float] = {}
    image_files_by_seq: dict[str, list[Path]] = {}

    for seq_p in seq_dirs:
        seq_name = seq_p.name
        img_files = sorted((seq_p / "img1").glob("*.jpg"))
        image_files_by_seq[seq_name] = img_files
        cache_file = seq_p / ".cached_dets.pkl"
        dets, d_time = extract_sequence_detections(
            detector=detector,
            image_files=img_files,
            cache_path=cache_file,
            conf_thr=min(0.05, args.low_thr),
            nms_iou_thr=args.nms_iou,
            device=device,
            detector_model_path=str(args.detector),
        )
        cached_dets[seq_name] = dets
        det_times[seq_name] = d_time

    trackers_to_run = (
        ["sort", "bytetrack", "ultralytics"] if args.tracker == "all" else [args.tracker]
    )

    all_summaries: dict[str, Any] = {}

    for trk_name in trackers_to_run:
        print(f"\n{'=' * 70}\n[*] Benchmarking Tracker: {trk_name.upper()}\n{'=' * 70}")
        preds_by_seq: dict[str, dict[int, list[tuple[int, list[float], float, int]]]] = {}
        speed_by_seq: dict[str, dict[str, float]] = {}

        for seq_p in seq_dirs:
            seq_name = seq_p.name
            img_files = image_files_by_seq[seq_name]
            num_frames = len(img_files)
            seq_det_time = det_times[seq_name]

            if trk_name == "sort":
                preds, trk_time = run_sort_on_detections(
                    seq_dets=cached_dets[seq_name],
                    conf_thr=args.high_thr,
                    max_age=args.max_age,
                    min_hits=args.min_hits,
                    iou_threshold=args.match_thr,
                    class_aware=not args.class_agnostic,
                )
                tracker_fps = num_frames / max(1e-4, trk_time)
                pipe_fps = num_frames / max(1e-4, seq_det_time + trk_time)
            elif trk_name == "bytetrack":
                preds, trk_time = run_bytetrack_on_detections(
                    seq_dets=cached_dets[seq_name],
                    high_thresh=args.high_thr,
                    low_thresh=args.low_thr,
                    new_track_thresh=args.new_track_thr,
                    match_thresh=args.match_thr,
                    second_match_thresh=args.second_match_thr,
                    max_age=args.max_age,
                    min_hits=args.min_hits,
                    class_aware=not args.class_agnostic,
                    fuse_score=not args.no_fuse_score,
                )
                tracker_fps = num_frames / max(1e-4, trk_time)
                pipe_fps = num_frames / max(1e-4, seq_det_time + trk_time)
            elif trk_name == "ultralytics":
                preds, trk_time, total_time = run_ultralytics_on_sequence(
                    detector=detector,
                    image_files=img_files,
                    conf_thr=args.low_thr,
                    nms_iou_thr=args.nms_iou,
                    device=device,
                )
                tracker_fps = num_frames / max(1e-4, trk_time)
                pipe_fps = num_frames / max(1e-4, total_time)
            else:
                raise ValueError(f"Unknown tracker: {trk_name}")

            preds_by_seq[seq_name] = preds
            speed_by_seq[seq_name] = {
                "tracker_fps": round(float(tracker_fps), 1),
                "tracker_latency_ms": round(float((trk_time / num_frames) * 1000.0), 2),
                "pipeline_fps": round(float(pipe_fps), 1),
            }

        summary = evaluate_tracker_predictions(
            seq_dirs=seq_dirs,
            pred_frames_by_seq=preds_by_seq,
            speed_by_seq=speed_by_seq,
            tracker_name=trk_name,
            split_name=args.split,
            detector_model=args.detector,
        )
        all_summaries[trk_name] = summary

        # Log run to MLflow
        mlflow.set_experiment("ThaiTraffic-Tracking")
        with mlflow.start_run(run_name=f"{trk_name}-{args.split}-benchmark"):
            mlflow.log_param("tracker", trk_name)
            mlflow.log_param("detector", args.detector)
            mlflow.log_param("split", args.split)
            mlflow.log_param("high_thr", args.high_thr)
            mlflow.log_param("low_thr", args.low_thr)
            mlflow.log_param("max_age", args.max_age)
            mlflow.log_param("min_hits", args.min_hits)
            mlflow.log_param("class_aware", not args.class_agnostic)
            mlflow.log_metric("overall_mota", summary["overall_mota"])
            mlflow.log_metric("overall_idf1", summary["overall_idf1"])
            mlflow.log_metric("total_idsw", summary["total_idsw"])
            mlflow.log_metric("total_fp", summary["total_fp"])
            mlflow.log_metric("total_fn", summary["total_fn"])
            mlflow.log_metric("tracker_fps", summary["mean_tracker_fps"])
            mlflow.log_metric("pipeline_fps", summary["mean_pipeline_fps"])

    # Pretty Print Comparative Table
    print("\n" + "=" * 90)
    print(f"             MOT BENCHMARK COMPARISON REPORT (Split: {args.split.upper()})")
    print("=" * 90)
    header = (
        f"{'Tracker':<20} | {'MOTA':<8} | {'IDF1':<8} | {'IDSW':<6} | "
        f"{'FP':<6} | {'FN':<6} | {'Trk FPS':<8} | {'Pipe FPS':<8}"
    )
    print(header)
    print("-" * 90)

    for trk_name, s in all_summaries.items():
        row = (
            f"{trk_name:<20} | "
            f"{s['overall_mota']:<8.4f} | "
            f"{s['overall_idf1']:<8.4f} | "
            f"{s['total_idsw']:<6} | "
            f"{s['total_fp']:<6} | "
            f"{s['total_fn']:<6} | "
            f"{s['mean_tracker_fps']:<8.1f} | "
            f"{s['mean_pipeline_fps']:<8.1f}"
        )
        print(row)
    print("=" * 90)

    # Save JSON report
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\n[+] Saved comparative evaluation report to: {args.output_json}")


if __name__ == "__main__":
    main()

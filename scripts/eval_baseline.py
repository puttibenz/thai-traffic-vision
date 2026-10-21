"""Script to evaluate the COCO Pretrained YOLO11n Baseline (EXP-001).

Uses custom detection core and metrics from `src.core.geometry` and `src.detection.metrics`.

Measures:
1. 5-Class Native Detection Metrics (car, motorcycle, pickup, truck, bus)
2. 4-Class Mapped Detection Metrics (pickup mapped to car/truck)
3. Inference Throughput & Latency (FPS, ms) on GPU (RTX 2070)
4. Logs results to MLflow and formats an engineering report.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import mlflow
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

from src.core.geometry import cxcywh_to_xyxy
from src.detection.metrics import compute_map, evaluate_class_ap

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]

# COCO to Native 5-Class mapping
# Class 2 (pickup) does not exist in COCO
COCO_TO_NATIVE = {
    2: 0,  # COCO car -> car
    3: 1,  # COCO motorcycle -> motorcycle
    7: 3,  # COCO truck -> truck
    5: 4,  # COCO bus -> bus
}


def benchmark_speed(
    model: YOLO, video_path: Path, num_frames: int = 150, device: str = "cuda:0"
) -> dict[str, float]:
    """Measure inference latency and FPS on video stream."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"fps": 0.0, "latency_ms": 0.0}

    frames = []
    while len(frames) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        return {"fps": 0.0, "latency_ms": 0.0}

    # Warmup
    for f in frames[:10]:
        _ = model.predict(f, device=device, verbose=False)

    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.synchronize()

    start_time = time.perf_counter()
    for f in frames[10:]:
        _ = model.predict(f, device=device, verbose=False)

    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.synchronize()

    total_time = time.perf_counter() - start_time
    num_timed = len(frames) - 10
    fps = num_timed / total_time
    latency_ms = (total_time / num_timed) * 1000.0

    return {"fps": float(fps), "latency_ms": float(latency_ms)}


def run_detection_evaluation(
    gt_dict: dict[str, list[tuple[int, list[float]]]],
    preds_dict: dict[str, list[tuple[int, float, list[float]]]],
    num_classes: int = 5,
) -> dict[str, dict[str, float]]:
    """Evaluate detection metrics for all classes using src.detection.metrics."""
    metrics: dict[str, dict[str, float]] = {}

    # Map string image stems to integer indices for consistent typing (int64)
    img_to_idx: dict[str, int] = {img_id: idx for idx, img_id in enumerate(gt_dict.keys())}

    for cls_id in range(num_classes):
        cls_name = TARGET_CLASSES[cls_id]

        p_boxes: list[list[float]] = []
        p_scores: list[float] = []
        p_imgs: list[int] = []
        gt_boxes_per_img: dict[int, np.ndarray] = {}
        total_gt = 0

        for img_id, gts in gt_dict.items():
            img_idx = img_to_idx[img_id]
            cls_gts = [box for c, box in gts if c == cls_id]
            gt_boxes_per_img[img_idx] = (
                np.array(cls_gts, dtype=np.float32)
                if cls_gts
                else np.zeros((0, 4), dtype=np.float32)
            )
            total_gt += len(cls_gts)

        for img_id, preds in preds_dict.items():
            img_idx = img_to_idx.get(img_id, -1)
            for p_cls, p_conf, p_box in preds:
                if p_cls == cls_id:
                    p_boxes.append(p_box)
                    p_scores.append(p_conf)
                    p_imgs.append(img_idx)

        p_boxes_arr = (
            np.array(p_boxes, dtype=np.float32)
            if p_boxes
            else np.zeros((0, 4), dtype=np.float32)
        )
        p_scores_arr = (
            np.array(p_scores, dtype=np.float32)
            if p_scores
            else np.zeros((0,), dtype=np.float32)
        )
        p_imgs_arr = (
            np.array(p_imgs, dtype=np.int64)
            if p_imgs
            else np.zeros((0,), dtype=np.int64)
        )

        cls_metric = evaluate_class_ap(
            pred_boxes_all=p_boxes_arr,
            pred_scores_all=p_scores_arr,
            pred_img_indices=p_imgs_arr,
            gt_boxes_per_img=gt_boxes_per_img,
            num_total_gt=total_gt,
        )
        metrics[cls_name] = cls_metric

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO11n Baseline (EXP-001)")
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval/det_eval"))
    parser.add_argument("--model", type=str, default="yolo11n.pt")
    parser.add_argument(
        "--video-benchmark",
        type=Path,
        default=Path("data/raw/scene_01_cctv/video.mp4"),
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("docs/experiments/EXP-001-results.json"),
    )
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[*] Loading model {args.model} on {device}...")
    model = YOLO(args.model)

    images_dir = args.eval_dir / "images"
    labels_dir = args.eval_dir / "labels"
    image_files = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))

    if not image_files:
        print(f"[-] No evaluation images found in {images_dir}")
        return

    print(f"[*] Evaluating on {len(image_files)} frames from {args.eval_dir}...")

    # Load Ground Truth and convert cxcywh to xyxy
    gt_native: dict[str, list[tuple[int, list[float]]]] = {}
    gt_mapped: dict[str, list[tuple[int, list[float]]]] = {}

    for img_path in image_files:
        img_id = img_path.stem
        lbl_path = labels_dir / f"{img_id}.txt"
        gt_native[img_id] = []
        gt_mapped[img_id] = []

        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                cls_id = int(parts[0])
                cxcywh = np.array([float(x) for x in parts[1:5]], dtype=np.float32)
                box_xyxy = cxcywh_to_xyxy(cxcywh).tolist()

                gt_native[img_id].append((cls_id, box_xyxy))

                # For 4-Class Mapped: map pickup (2) -> car (0)
                mapped_cls = 0 if cls_id == 2 else cls_id
                gt_mapped[img_id].append((mapped_cls, box_xyxy))

    # Run Predictions
    preds_native: dict[str, list[tuple[int, float, list[float]]]] = {}
    preds_mapped: dict[str, list[tuple[int, float, list[float]]]] = {}

    for img_path in tqdm(image_files, desc="Running Inference"):
        img_id = img_path.stem
        preds_native[img_id] = []
        preds_mapped[img_id] = []

        results = model.predict(
            source=str(img_path),
            conf=args.conf,
            device=device,
            classes=list(COCO_TO_NATIVE.keys()),
            verbose=False,
        )

        for box in results[0].boxes:
            coco_cls = int(box.cls.item())
            if coco_cls not in COCO_TO_NATIVE:
                continue
            conf = float(box.conf.item())
            cxcywh = box.xywhn[0].cpu().numpy().astype(np.float32)
            xyxy = cxcywh_to_xyxy(cxcywh).tolist()

            target_cls = COCO_TO_NATIVE[coco_cls]
            preds_native[img_id].append((target_cls, conf, xyxy))

            mapped_cls = 0 if target_cls == 2 else target_cls
            preds_mapped[img_id].append((mapped_cls, conf, xyxy))

    # Compute Metrics using src.detection.metrics
    print("[*] Computing 5-Class Native Metrics (via src.detection.metrics)...")
    native_metrics = run_detection_evaluation(gt_native, preds_native, 5)

    print("[*] Computing 4-Class Mapped Metrics (via src.detection.metrics)...")
    mapped_metrics = run_detection_evaluation(gt_mapped, preds_mapped, 5)

    # Benchmark Speed
    speed_metrics = {"fps": 0.0, "latency_ms": 0.0}
    if args.video_benchmark.exists():
        print(f"[*] Benchmarking throughput on {args.video_benchmark}...")
        speed_metrics = benchmark_speed(model, args.video_benchmark, device=device)

    # Calculate overall mAPs with compute_map
    native_map50, native_map50_95 = compute_map(native_metrics, ignore_empty_gt=False)

    mapped_valid_classes = [c for c in TARGET_CLASSES if c != "pickup"]
    mapped_map50, mapped_map50_95 = compute_map(
        mapped_metrics, classes_to_include=mapped_valid_classes, ignore_empty_gt=False
    )

    results_data = {
        "experiment_id": "EXP-001",
        "model": args.model,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "num_eval_frames": len(image_files),
        "native_5class": {
            "mAP50": native_map50,
            "mAP50_95": native_map50_95,
            "classes": native_metrics,
        },
        "mapped_4class": {
            "mAP50": mapped_map50,
            "mAP50_95": mapped_map50_95,
            "classes": {k: v for k, v in mapped_metrics.items() if k != "pickup"},
        },
        "performance": speed_metrics,
    }

    # Save JSON results
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results_data, indent=2), encoding="utf-8")

    # Log to MLflow
    mlflow.set_experiment("ThaiTraffic-Detection")
    with mlflow.start_run(run_name="EXP-001-baseline-yolo11n-refactored"):
        mlflow.log_param("model", args.model)
        mlflow.log_param("device", device)
        mlflow.log_param("eval_frames", len(image_files))
        mlflow.log_metric("native_mAP50", native_map50)
        mlflow.log_metric("native_mAP50_95", native_map50_95)
        mlflow.log_metric("mapped_mAP50", mapped_map50)
        mlflow.log_metric("mapped_mAP50_95", mapped_map50_95)
        mlflow.log_metric("fps", speed_metrics["fps"])
        mlflow.log_metric("latency_ms", speed_metrics["latency_ms"])

        for cls_name, vals in native_metrics.items():
            mlflow.log_metric(f"native_AP50_{cls_name}", vals["ap50"])

    # Pretty Print Summary
    print("\n" + "=" * 65)
    print("        EXP-001: BASELINE EVALUATION REPORT (REFACTORED)")
    print("=" * 65)
    print(f"Device: {results_data['gpu_name']} | Frames: {len(image_files)}")
    fps_val = speed_metrics["fps"]
    lat_val = speed_metrics["latency_ms"]
    print(f"Throughput: {fps_val:.1f} FPS | Latency: {lat_val:.2f} ms")
    print("-" * 65)
    print("5-Class Native Detection Metrics:")
    print(f"  Overall mAP@50:    {native_map50:.4f}")
    print(f"  Overall mAP@50-95: {native_map50_95:.4f}")
    for cls_name, vals in native_metrics.items():
        print(f"    - {cls_name:<12} | AP@50: {vals['ap50']:.4f} | AP@50-95: {vals['ap50_95']:.4f}")

    print("-" * 65)
    print("4-Class Mapped (Fair COCO Comparison - Pickup Mapped to Car):")
    print(f"  Overall mAP@50:    {mapped_map50:.4f}")
    print(f"  Overall mAP@50-95: {mapped_map50_95:.4f}")
    print("=" * 65)
    print(f"[+] Full JSON saved to: {args.output_json}")
    print("[+] Metrics logged to MLflow (mlruns/)")


if __name__ == "__main__":
    main()

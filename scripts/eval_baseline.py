"""Script to evaluate the COCO Pretrained YOLO11n Baseline (EXP-001).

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

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]

# COCO to Native 5-Class mapping
# Class 2 (pickup) does not exist in COCO
COCO_TO_NATIVE = {
    2: 0,  # COCO car -> car
    3: 1,  # COCO motorcycle -> motorcycle
    7: 3,  # COCO truck -> truck
    5: 4,  # COCO bus -> bus
}


def box_iou_xywh(box1: np.ndarray, box2: np.ndarray) -> np.ndarray:
    """Compute IoU between two sets of boxes in xywh format (normalized)."""
    # Convert xywh to xyxy
    b1_x1, b1_x2 = box1[:, 0] - box1[:, 2] / 2, box1[:, 0] + box1[:, 2] / 2
    b1_y1, b1_y2 = box1[:, 1] - box1[:, 3] / 2, box1[:, 1] + box1[:, 3] / 2
    b2_x1, b2_x2 = box2[:, 0] - box2[:, 2] / 2, box2[:, 0] + box2[:, 2] / 2
    b2_y1, b2_y2 = box2[:, 1] - box2[:, 3] / 2, box2[:, 1] + box2[:, 3] / 2

    # Intersection
    inter_x1 = np.maximum(b1_x1[:, None], b2_x1)
    inter_y1 = np.maximum(b1_y1[:, None], b2_y1)
    inter_x2 = np.minimum(b1_x2[:, None], b2_x2)
    inter_y2 = np.minimum(b1_y2[:, None], b2_y2)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # Union
    b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union_area = b1_area[:, None] + b2_area - inter_area

    return np.where(union_area > 0, inter_area / union_area, 0.0)


def compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute COCO 101-point interpolated Average Precision."""
    if len(recalls) == 0:
        return 0.0
    r_points = np.linspace(0.0, 1.0, 101)
    p_interp = []
    for r in r_points:
        prec_valid = precisions[recalls >= r]
        p_interp.append(np.max(prec_valid) if len(prec_valid) > 0 else 0.0)
    return float(np.mean(p_interp))


def evaluate_detection(
    ground_truths: dict[str, list[tuple[int, list[float]]]],
    predictions: dict[str, list[tuple[int, float, list[float]]]],
    num_classes: int,
    iou_thresholds: list[float],
) -> dict[str, dict[str, float]]:
    """Evaluate detection metrics across IoU thresholds."""
    metrics: dict[str, dict[str, float]] = {}

    for cls_id in range(num_classes):
        cls_name = TARGET_CLASSES[cls_id] if cls_id < len(TARGET_CLASSES) else f"class_{cls_id}"
        n_gt = sum(sum(1 for c, _ in gts if c == cls_id) for gts in ground_truths.values())

        if n_gt == 0:
            metrics[cls_name] = {"ap50": 0.0, "ap50_95": 0.0, "precision": 0.0, "recall": 0.0}
            continue

        # Collect all predictions for this class across images
        cls_preds: list[tuple[str, float, list[float]]] = []
        for img_id, preds in predictions.items():
            for p_cls, p_conf, p_box in preds:
                if p_cls == cls_id:
                    cls_preds.append((img_id, p_conf, p_box))

        if not cls_preds:
            metrics[cls_name] = {"ap50": 0.0, "ap50_95": 0.0, "precision": 0.0, "recall": 0.0}
            continue

        # Sort by confidence descending
        cls_preds.sort(key=lambda x: x[1], reverse=True)

        ap_list = []
        rec50, prec50 = 0.0, 0.0

        for iou_thr in iou_thresholds:
            tp = np.zeros(len(cls_preds))
            fp = np.zeros(len(cls_preds))
            detected_gt: dict[str, set[int]] = {img_id: set() for img_id in ground_truths}

            for pred_idx, (img_id, _, p_box) in enumerate(cls_preds):
                img_gts = [box for c, box in ground_truths.get(img_id, []) if c == cls_id]
                if not img_gts:
                    fp[pred_idx] = 1.0
                    continue

                ious = box_iou_xywh(np.array([p_box]), np.array(img_gts))[0]
                best_gt_idx = int(np.argmax(ious))
                best_iou = float(ious[best_gt_idx])

                if best_iou >= iou_thr and best_gt_idx not in detected_gt[img_id]:
                    tp[pred_idx] = 1.0
                    detected_gt[img_id].add(best_gt_idx)
                else:
                    fp[pred_idx] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / n_gt
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)

            ap = compute_ap_101(recalls, precisions)
            ap_list.append(ap)

            if abs(iou_thr - 0.50) < 1e-4:
                rec50 = float(recalls[-1]) if len(recalls) > 0 else 0.0
                prec50 = float(precisions[-1]) if len(precisions) > 0 else 0.0

        metrics[cls_name] = {
            "ap50": float(ap_list[0]),
            "ap50_95": float(np.mean(ap_list)),
            "precision": prec50,
            "recall": rec50,
        }

    return metrics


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

    # Load Ground Truth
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
                box = [float(x) for x in parts[1:5]]
                gt_native[img_id].append((cls_id, box))

                # For 4-Class Mapped: map pickup (2) -> car (0)
                mapped_cls = 0 if cls_id == 2 else cls_id
                gt_mapped[img_id].append((mapped_cls, box))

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
            xywh = box.xywhn[0].tolist()

            target_cls = COCO_TO_NATIVE[coco_cls]
            preds_native[img_id].append((target_cls, conf, xywh))

            mapped_cls = 0 if target_cls == 2 else target_cls
            preds_mapped[img_id].append((mapped_cls, conf, xywh))

    iou_thresholds = [round(x, 2) for x in np.linspace(0.50, 0.95, 10)]

    # Compute Metrics
    print("[*] Computing 5-Class Native Metrics...")
    native_metrics = evaluate_detection(gt_native, preds_native, 5, iou_thresholds)

    print("[*] Computing 4-Class Mapped Metrics...")
    mapped_metrics = evaluate_detection(gt_mapped, preds_mapped, 5, iou_thresholds)

    # Benchmark Speed
    speed_metrics = {"fps": 0.0, "latency_ms": 0.0}
    if args.video_benchmark.exists():
        print(f"[*] Benchmarking throughput on {args.video_benchmark}...")
        speed_metrics = benchmark_speed(model, args.video_benchmark, device=device)

    # Calculate overall mAPs
    native_map50 = float(np.mean([m["ap50"] for m in native_metrics.values()]))
    native_map50_95 = float(np.mean([m["ap50_95"] for m in native_metrics.values()]))

    # For mapped, exclude pickup (class 2) from calculation
    mapped_valid_classes = [c for c in TARGET_CLASSES if c != "pickup"]
    mapped_map50 = float(np.mean([mapped_metrics[c]["ap50"] for c in mapped_valid_classes]))
    mapped_map50_95 = float(np.mean([mapped_metrics[c]["ap50_95"] for c in mapped_valid_classes]))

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
    with mlflow.start_run(run_name="EXP-001-baseline-yolo11n"):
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
    print("        EXP-001: BASELINE EVALUATION REPORT (YOLO11n)")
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

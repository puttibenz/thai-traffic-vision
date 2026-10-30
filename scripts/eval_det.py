"""Evaluation script for YOLO11 models on Thai traffic splits (Issue #12 / W04-2).

Uses custom detection core and metrics:
- Custom Batched NMS (src.core.geometry.batched_nms)
- COCO-compliant 101-point interpolated AP & mAP (src.detection.metrics)
- Measures 5-Class Native mAP, 4-Class Mapped mAP, and GPU throughput (FPS, latency ms)
- Logs evaluation runs to MLflow and exports structured JSON reports
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import mlflow
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from src.core.geometry import batched_nms, cxcywh_to_xyxy
from src.detection.metrics import compute_map, evaluate_class_ap

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]

# COCO to Native 5-Class mapping
COCO_TO_NATIVE = {
    2: 0,  # COCO car -> car
    3: 1,  # COCO motorcycle -> motorcycle
    7: 3,  # COCO truck -> truck
    5: 4,  # COCO bus -> bus
}


def benchmark_speed(
    model: YOLO,
    video_path: Path,
    imgsz: int = 640,
    num_frames: int = 150,
    device: str = "cuda:0",
) -> dict[str, float]:
    """Measure inference throughput (FPS) and latency (ms) on video stream."""
    if not video_path.exists():
        return {"fps": 0.0, "latency_ms": 0.0}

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
        _ = model.predict(f, imgsz=imgsz, device=device, verbose=False)

    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.synchronize()

    start_time = time.perf_counter()
    for f in frames[10:]:
        _ = model.predict(f, imgsz=imgsz, device=device, verbose=False)

    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.synchronize()

    total_time = time.perf_counter() - start_time
    num_timed = len(frames) - 10
    fps = num_timed / total_time
    latency_ms = (total_time / num_timed) * 1000.0

    return {"fps": float(round(fps, 2)), "latency_ms": float(round(latency_ms, 2))}


def run_model_inference(
    model: YOLO,
    image_files: list[Path],
    conf_raw: float = 0.01,
    nms_iou_thr: float = 0.65,
    imgsz: int = 640,
    device: str = "cuda:0",
) -> tuple[dict[str, list[tuple[int, float, list[float]]]], bool]:
    """Run model inference with custom batched_nms suppression.

    Returns:
        preds_dict: dict mapping img_id -> list of (cls_id, conf, [x1, y1, x2, y2])
        is_coco: True if base model has 80 classes
    """
    preds_dict: dict[str, list[tuple[int, float, list[float]]]] = {}

    # Check if model has 80 classes (COCO) or 5 classes
    num_model_classes = len(model.names) if hasattr(model, "names") else 80
    is_coco = num_model_classes == 80

    for img_p in tqdm(image_files, desc=f"Inference ({model.model_name or 'model'})"):
        img_id = img_p.stem
        preds_dict[img_id] = []

        # Predict with high iou threshold so Ultralytics does not aggressively pre-suppress
        results = model.predict(
            source=str(img_p),
            conf=conf_raw,
            iou=0.99,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )

        boxes_list = []
        scores_list = []
        classes_list = []

        for box in results[0].boxes:
            raw_cls = int(box.cls.item())
            conf = float(box.conf.item())
            xyxy = box.xyxy[0].cpu().numpy().tolist()

            if is_coco:
                if raw_cls in COCO_TO_NATIVE:
                    target_cls = COCO_TO_NATIVE[raw_cls]
                    boxes_list.append(xyxy)
                    scores_list.append(conf)
                    classes_list.append(target_cls)
            else:
                if 0 <= raw_cls < len(TARGET_CLASSES):
                    boxes_list.append(xyxy)
                    scores_list.append(conf)
                    classes_list.append(raw_cls)

        if boxes_list:
            b_arr = np.array(boxes_list, dtype=np.float32)
            s_arr = np.array(scores_list, dtype=np.float32)
            c_arr = np.array(classes_list, dtype=np.int64)

            # Apply custom batched_nms from src.core.geometry
            keep_indices = batched_nms(b_arr, s_arr, c_arr, iou_thr=nms_iou_thr)
            for idx in keep_indices:
                preds_dict[img_id].append((int(c_arr[idx]), float(s_arr[idx]), b_arr[idx].tolist()))

    return preds_dict, is_coco


def load_ground_truth(
    image_files: list[Path],
    labels_dir: Path,
) -> tuple[
    dict[str, list[tuple[int, list[float]]]],
    dict[str, list[tuple[int, list[float]]]],
    dict[str, int],
]:
    """Load GT annotations and convert normalized cxcywh to pixel xyxy.

    Returns:
        gt_native, gt_mapped, img_to_idx
    """
    gt_native: dict[str, list[tuple[int, list[float]]]] = {}
    gt_mapped: dict[str, list[tuple[int, list[float]]]] = {}
    img_to_idx: dict[str, int] = {p.stem: idx for idx, p in enumerate(image_files)}

    for img_p in image_files:
        img_id = img_p.stem
        gt_native[img_id] = []
        gt_mapped[img_id] = []

        # Read dimensions via Image header (avoids decoding full pixel buffer)
        try:
            with Image.open(img_p) as im:
                w, h = im.size
        except Exception:
            h, w = 1080, 1920

        lbl_p = labels_dir / f"{img_id}.txt"
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    norm_cxcywh = np.array([float(x) for x in parts[1:5]], dtype=np.float32)
                    norm_xyxy = cxcywh_to_xyxy(norm_cxcywh)

                    # Scale to pixel coordinates
                    px_xyxy = [
                        float(norm_xyxy[0] * w),
                        float(norm_xyxy[1] * h),
                        float(norm_xyxy[2] * w),
                        float(norm_xyxy[3] * h),
                    ]

                    gt_native[img_id].append((cls_id, px_xyxy))

                    # 4-class mapped: map pickup (2) -> car (0)
                    mapped_cls = 0 if cls_id == 2 else cls_id
                    gt_mapped[img_id].append((mapped_cls, px_xyxy))

    return gt_native, gt_mapped, img_to_idx


def evaluate_predictions(
    gt_dict: dict[str, list[tuple[int, list[float]]]],
    preds_dict: dict[str, list[tuple[int, float, list[float]]]],
    img_to_idx: dict[str, int],
    num_classes: int = 5,
) -> dict[str, dict[str, float]]:
    """Evaluate detection metrics for all classes using src.detection.metrics."""
    metrics: dict[str, dict[str, float]] = {}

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
            np.array(p_boxes, dtype=np.float32) if p_boxes else np.zeros((0, 4), dtype=np.float32)
        )
        p_scores_arr = (
            np.array(p_scores, dtype=np.float32) if p_scores else np.zeros((0,), dtype=np.float32)
        )
        p_imgs_arr = np.array(p_imgs, dtype=np.int64) if p_imgs else np.zeros((0,), dtype=np.int64)

        cls_metric = evaluate_class_ap(
            pred_boxes_all=p_boxes_arr,
            pred_scores_all=p_scores_arr,
            pred_img_indices=p_imgs_arr,
            gt_boxes_per_img=gt_boxes_per_img,
            num_total_gt=total_gt,
        )
        metrics[cls_name] = cls_metric

    return metrics


def evaluate_single_model(
    model_path: str,
    image_files: list[Path],
    gt_native: dict[str, list[tuple[int, list[float]]]],
    gt_mapped: dict[str, list[tuple[int, list[float]]]],
    img_to_idx: dict[str, int],
    conf_raw: float = 0.01,
    nms_iou: float = 0.65,
    imgsz: int = 640,
    device: str = "cuda:0",
    video_benchmark: Path | None = None,
) -> dict[str, Any]:
    """Evaluate one model on full dataset and benchmark speed."""
    print(f"\n[*] Evaluating model: {model_path} on {device}...")
    model = YOLO(model_path)

    preds_native, is_coco = run_model_inference(
        model=model,
        image_files=image_files,
        conf_raw=conf_raw,
        nms_iou_thr=nms_iou,
        imgsz=imgsz,
        device=device,
    )

    # For 4-Class Mapped predictions: map pickup (2) -> car (0) and re-run batched_nms
    # so overlapping car + pickup predictions on the same vehicle are suppressed
    preds_mapped: dict[str, list[tuple[int, float, list[float]]]] = {}
    for img_id, preds in preds_native.items():
        if not preds:
            preds_mapped[img_id] = []
            continue
        m_classes = np.array([0 if p_cls == 2 else p_cls for p_cls, _, _ in preds], dtype=np.int64)
        m_scores = np.array([conf for _, conf, _ in preds], dtype=np.float32)
        m_boxes = np.array([box for _, _, box in preds], dtype=np.float32)
        keep_idx = batched_nms(m_boxes, m_scores, m_classes, iou_thr=nms_iou)
        preds_mapped[img_id] = [
            (int(m_classes[i]), float(m_scores[i]), m_boxes[i].tolist()) for i in keep_idx
        ]

    native_metrics = evaluate_predictions(gt_native, preds_native, img_to_idx, 5)
    mapped_metrics = evaluate_predictions(gt_mapped, preds_mapped, img_to_idx, 5)

    native_map50, native_map50_95 = compute_map(native_metrics, ignore_empty_gt=False)
    mapped_classes = [c for c in TARGET_CLASSES if c != "pickup"]
    mapped_map50, mapped_map50_95 = compute_map(
        mapped_metrics, classes_to_include=mapped_classes, ignore_empty_gt=False
    )

    speed_metrics = {"fps": 0.0, "latency_ms": 0.0}
    if video_benchmark and video_benchmark.exists():
        speed_metrics = benchmark_speed(model, video_benchmark, imgsz=imgsz, device=device)

    return {
        "model_path": model_path,
        "is_coco_pretrained": is_coco,
        "native_5class": {
            "mAP50": round(native_map50, 4),
            "mAP50_95": round(native_map50_95, 4),
            "classes": native_metrics,
        },
        "mapped_4class": {
            "mAP50": round(mapped_map50, 4),
            "mAP50_95": round(mapped_map50_95, 4),
            "classes": {k: v for k, v in mapped_metrics.items() if k != "pickup"},
        },
        "speed": speed_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO11 models on Thai traffic splits")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolo11n.pt", "models/yolo11n_thai_v1.pt", "models/yolo11s_thai_v1.pt"],
        help="List of model paths or weights",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed/vehicles"),
        help="Base processed data directory",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        choices=["dev", "test", "train"],
        help="Split to evaluate on",
    )
    parser.add_argument(
        "--conf-raw",
        type=float,
        default=0.01,
        help="Raw confidence threshold before custom batched_nms",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.65,
        help="IoU threshold for custom batched_nms",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=800,
        help="Input image resolution (default: 800 for YOLO11s v4)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Device to run inference",
    )
    parser.add_argument(
        "--video-benchmark",
        type=Path,
        default=Path("data/raw/scene_01_cctv/video.mp4"),
        help="Video file for throughput latency benchmarking",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path to save evaluation summary JSON",
    )
    args = parser.parse_args()

    split_dir = args.data_dir / args.split
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    image_files = sorted(
        list(images_dir.glob("*.jpg"))
        + list(images_dir.glob("*.jpeg"))
        + list(images_dir.glob("*.png"))
    )

    if not image_files:
        print(f"[-] No evaluation images found in {images_dir}")
        return

    print(f"[*] Found {len(image_files)} frames in split '{args.split}' ({split_dir})")
    gt_native, gt_mapped, img_to_idx = load_ground_truth(image_files, labels_dir)

    all_results = {}
    mlflow.set_experiment("ThaiTraffic-Detection")

    for m_path in args.models:
        # Check if file exists or is ultralytics standard
        if not Path(m_path).exists() and not m_path.endswith(".pt"):
            print(f"[-] Skipping missing model: {m_path}")
            continue

        res = evaluate_single_model(
            model_path=m_path,
            image_files=image_files,
            gt_native=gt_native,
            gt_mapped=gt_mapped,
            img_to_idx=img_to_idx,
            conf_raw=args.conf_raw,
            nms_iou=args.nms_iou,
            imgsz=args.imgsz,
            device=args.device,
            video_benchmark=args.video_benchmark,
        )
        all_results[m_path] = res

        # Log to MLflow
        run_tag = f"eval-{args.split}-{Path(m_path).stem}"
        with mlflow.start_run(run_name=run_tag):
            mlflow.log_param("model", m_path)
            mlflow.log_param("split", args.split)
            mlflow.log_param("conf_raw", args.conf_raw)
            mlflow.log_param("nms_iou", args.nms_iou)
            mlflow.log_param("imgsz", args.imgsz)
            mlflow.log_metric("native_mAP50", res["native_5class"]["mAP50"])
            mlflow.log_metric("native_mAP50_95", res["native_5class"]["mAP50_95"])
            mlflow.log_metric("mapped_mAP50", res["mapped_4class"]["mAP50"])
            mlflow.log_metric("mapped_mAP50_95", res["mapped_4class"]["mAP50_95"])
            mlflow.log_metric("fps", res["speed"]["fps"])
            mlflow.log_metric("latency_ms", res["speed"]["latency_ms"])
            for cls_name, vals in res["native_5class"]["classes"].items():
                mlflow.log_metric(f"native_AP50_{cls_name}", vals["ap50"])

    # Pretty Print Comparative Table
    print("\n" + "=" * 80)
    print(f"EVAL SUMMARY (Split: {args.split.upper()} — {len(image_files)} frames)")
    print("=" * 80)
    header = (
        f"{'Model':<22} | {'mAP@50':<7} | {'mAP@50-95':<9} | "
        f"{'moto':<7} | {'pickup':<7} | {'FPS':<5}"
    )
    print(header)
    print("-" * 80)

    for m_path, res in all_results.items():
        m_name = Path(m_path).name[:21]
        m50 = res["native_5class"]["mAP50"]
        m50_95 = res["native_5class"]["mAP50_95"]
        moto_ap = res["native_5class"]["classes"].get("motorcycle", {}).get("ap50", 0.0)
        pick_ap = res["native_5class"]["classes"].get("pickup", {}).get("ap50", 0.0)
        fps = res["speed"]["fps"]
        print(
            f"{m_name:<22} | {m50:<7.4f} | {m50_95:<9.4f} | "
            f"{moto_ap:<7.4f} | {pick_ap:<7.4f} | {fps:<5.1f}"
        )

    print("=" * 84)

    # Save output JSON
    if args.output_json:
        out_json = args.output_json
    else:
        model_tag = (
            Path(list(all_results.keys())[0]).stem
            if len(all_results) == 1
            else "multi-model"
        )
        out_json = Path(f"docs/experiments/eval-{model_tag}-{args.split}-results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"[+] Saved evaluation JSON to: {out_json}")


if __name__ == "__main__":
    main()

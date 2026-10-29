"""Detailed Stage Profiler and Pipeline Benchmark Tool for Week 13 (Issue #75 / W13-5).

Measures latency distribution (p50, p90, p95, p99, mean, max) across 5 pipeline stages:
1. Decode (video frame read)
2. Detect (vehicle detector + batched NMS)
3. Track + Analytics (ByteTrack + LineCounter + ZoneMonitor + SpeedEstimator)
4. ALPR (plate detector crop + rectify + CRNN OCR + track voting)
5. Draw + Privacy (bounding box overlay + plate privacy blur + JPEG encoding)
Also measures GPU peak VRAM usage and evaluates accuracy parity against baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from src.alpr.crnn import CRNN, preprocess_plate_band
from src.alpr.ctc import ctc_greedy_decode
from src.alpr.synth import THAI_PLATE_CHARSET
from src.core.geometry import batched_nms
from src.core.onnx_runner import ONNXSessionWrapper
from src.detection.metrics import compute_map, evaluate_class_ap
from src.evaluation.ocr_eval import evaluate_ocr_predictions, normalize_plate_text
from src.pipeline.engine import PipelineEngine
from src.pipeline.privacy import blur_plates, compute_bumper_fallback_box

logger = logging.getLogger(__name__)

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]


@dataclass
class StageLatencyStats:
    """Statistical summary of stage latency measurements in milliseconds."""

    mean: float
    p50: float
    p90: float
    p95: float
    p99: float
    min: float
    max: float
    count: int


def compute_latency_stats(samples_ms: list[float]) -> dict[str, float]:
    """Compute summary statistics for a list of latency measurements."""
    if not samples_ms:
        return {
            "mean": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
            "count": 0,
        }

    arr = np.array(samples_ms, dtype=np.float64)
    p50, p90, p95, p99 = np.percentile(arr, [50, 90, 95, 99])
    return {
        "mean": float(round(float(np.mean(arr)), 3)),
        "p50": float(round(float(p50), 3)),
        "p90": float(round(float(p90), 3)),
        "p95": float(round(float(p95), 3)),
        "p99": float(round(float(p99), 3)),
        "min": float(round(float(np.min(arr)), 3)),
        "max": float(round(float(np.max(arr)), 3)),
        "count": len(samples_ms),
    }


def benchmark_single_config(
    video_path: str | Path,
    scene_config_path: str | Path,
    pipeline_config_path: str | Path = "configs/pipeline.yaml",
    backend: str = "pytorch_fp32",
    device: str = "cuda",
    warmup_frames: int = 30,
    benchmark_frames: int = 300,
    privacy_mode: bool = True,
) -> dict[str, Any]:
    """Profile latency and throughput of a single pipeline configuration."""
    v_path = Path(video_path)
    if not v_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    s_path = Path(scene_config_path)
    if not s_path.exists():
        raise FileNotFoundError(f"Scene config not found: {scene_config_path}")
    p_path = Path(pipeline_config_path)
    if not p_path.exists():
        raise FileNotFoundError(f"Pipeline config not found: {pipeline_config_path}")

    use_cuda = "cuda" in device and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    engine = PipelineEngine(
        job_id=f"bench-{backend}",
        source_url=v_path,
        scene_config_path=s_path,
        config_path=p_path,
        privacy_mode=privacy_mode,
        backend_override=backend,
        device_override=device,
    )

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot decode frames from video: {v_path}")

    decode_times: list[float] = []
    detect_times: list[float] = []
    track_analytics_times: list[float] = []
    alpr_times: list[float] = []
    alpr_frame_times: list[float] = []
    draw_privacy_times: list[float] = []
    frame_total_times: list[float] = []
    plate_cache: dict[int, tuple[float, float, float, float]] = {}

    total_target = warmup_frames + benchmark_frames
    frame_idx = 0

    while frame_idx < total_target:
        # 1. Decode
        t0 = time.perf_counter()
        ret, frame_bgr = cap.read()
        if not ret or frame_bgr is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                break
        t_decode = (time.perf_counter() - t0) * 1000.0

        frame_idx += 1
        is_measuring = frame_idx > warmup_frames

        # 2. Detect
        if use_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        dets = engine._run_detector(frame_bgr)
        if use_cuda:
            torch.cuda.synchronize()
        t_detect = (time.perf_counter() - t1) * 1000.0

        # 3. Track + Analytics
        t2 = time.perf_counter()
        tracks = engine.tracker.update(dets)
        speeds_kmh = (
            engine.speed_estimator.update(tracks, frame_idx)
            if engine.speed_estimator is not None
            else {}
        )
        _ = engine.line_counter.update(tracks, frame_idx, fps=engine.fps)
        _ = engine.zone_monitor.update(tracks, frame_idx, fps=engine.fps, speeds_kmh=speeds_kmh)
        t_track_analytics = (time.perf_counter() - t2) * 1000.0

        # 4. ALPR
        t_alpr_ms_this_frame = 0.0
        if engine.alpr_enabled and (frame_idx % engine.sample_interval == 0):
            h_img, w_img = frame_bgr.shape[:2]
            for trk in tracks:
                x1, y1, x2, y2 = trk.to_xyxy()
                bw = x2 - x1
                bh = y2 - y1
                is_gate = engine.scene_profile == "gate_alpr"
                min_w = engine.min_veh_w if is_gate else engine.min_veh_w * 1.5
                min_h = engine.min_veh_h if is_gate else engine.min_veh_h * 1.5

                if bw >= min_w and bh >= min_h:
                    ix1 = int(np.clip(np.floor(x1), 0, w_img))
                    iy1 = int(np.clip(np.floor(y1), 0, h_img))
                    ix2 = int(np.clip(np.ceil(x2), 0, w_img))
                    iy2 = int(np.clip(np.ceil(y2), 0, h_img))

                    if ix2 > ix1 and iy2 > iy1:
                        crop = frame_bgr[iy1:iy2, ix1:ix2]
                        if use_cuda:
                            torch.cuda.synchronize()
                        t_alpr_start = time.perf_counter()
                        if engine.plate_detector is not None:
                            plate_dets = engine.plate_detector.detect_and_rectify(crop)
                            if plate_dets and plate_dets[0].rectified is not None:
                                p_d = plate_dets[0]
                                ch, cw = crop.shape[:2]
                                plate_cache[trk.track_id] = (
                                    float(p_d.bbox[0]) / max(cw, 1),
                                    float(p_d.bbox[1]) / max(ch, 1),
                                    float(p_d.bbox[2]) / max(cw, 1),
                                    float(p_d.bbox[3]) / max(ch, 1),
                                )
                                r = p_d.rectified
                                if r.top_band is not None:
                                    if engine.crnn_onnx is not None:
                                        t_band = preprocess_plate_band(r.top_band)
                                        _ = engine.crnn_onnx.run(t_band.numpy())
                                    elif engine.crnn_model is not None:
                                        t_band = preprocess_plate_band(r.top_band)
                                        t_band = t_band.to(engine._crnn_device)
                                        if engine._use_half:
                                            t_band = t_band.half()
                                        with torch.no_grad():
                                            _ = engine.crnn_model(t_band)
                        if use_cuda:
                            torch.cuda.synchronize()
                        t_single_alpr = (time.perf_counter() - t_alpr_start) * 1000.0
                        t_alpr_ms_this_frame += t_single_alpr
                        if is_measuring:
                            alpr_times.append(t_single_alpr)

        # 5. Draw + Privacy Blurring (ROI-specific blurring matching PipelineEngine)
        t3 = time.perf_counter()
        vis = frame_bgr.copy()
        if engine.privacy_mode:
            boxes_to_blur = []
            h_vis, w_vis = vis.shape[:2]
            for trk in tracks:
                tid = trk.track_id
                tx1, ty1, tx2, ty2 = trk.to_xyxy()
                tx1 = float(np.clip(np.floor(tx1), 0, w_vis))
                ty1 = float(np.clip(np.floor(ty1), 0, h_vis))
                tx2 = float(np.clip(np.ceil(tx2), 0, w_vis))
                ty2 = float(np.clip(np.ceil(ty2), 0, h_vis))
                tw = max(0.0, tx2 - tx1)
                th = max(0.0, ty2 - ty1)

                if tid in plate_cache and tw > 0 and th > 0:
                    rx1, ry1, rx2, ry2 = plate_cache[tid]
                    px1 = tx1 + rx1 * tw
                    py1 = ty1 + ry1 * th
                    px2 = tx1 + rx2 * tw
                    py2 = ty1 + ry2 * th
                    boxes_to_blur.append([px1, py1, px2, py2])
                elif engine.scene_profile == "gate_alpr":
                    fbox = compute_bumper_fallback_box(
                        [tx1, ty1, tx2, ty2],
                        bottom_ratio=engine.bumper_fallback_ratio,
                    )
                    boxes_to_blur.append(fbox.tolist())

            vis = blur_plates(vis, boxes_to_blur, blur_strength=engine.blur_strength, copy=False)

        for trk in tracks:
            bx1, by1, bx2, by2 = [int(v) for v in trk.to_xyxy()]
            cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 255, 0), 2)

        _ = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        t_draw_privacy = (time.perf_counter() - t3) * 1000.0

        t_frame_async = t_decode + t_detect + t_track_analytics + t_draw_privacy

        if is_measuring:
            decode_times.append(t_decode)
            detect_times.append(t_detect)
            track_analytics_times.append(t_track_analytics)
            draw_privacy_times.append(t_draw_privacy)
            alpr_frame_times.append(t_alpr_ms_this_frame)
            frame_total_times.append(t_frame_async)

    cap.release()

    peak_vram = (
        float(round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2))
        if use_cuda
        else 0.0
    )

    stats_total_async = compute_latency_stats(frame_total_times)
    fps_async = (
        float(round(1000.0 / stats_total_async["mean"], 2))
        if stats_total_async["mean"] > 0
        else 0.0
    )

    avg_alpr_frame_load = float(np.mean(alpr_frame_times)) if alpr_frame_times else 0.0
    sync_mean = stats_total_async["mean"] + avg_alpr_frame_load
    fps_sync = float(round(1000.0 / sync_mean, 2)) if sync_mean > 0 else 0.0

    return {
        "backend": backend,
        "effective_device": engine.device,
        "scene_id": engine.scene_data.get("scene_id", "unknown"),
        "scene_profile": engine.scene_profile,
        "warmup_frames": warmup_frames,
        "benchmark_frames": len(frame_total_times),
        "fps": fps_async,
        "synchronous_fps": fps_sync,
        "peak_vram_mb": peak_vram,
        "stages_ms": {
            "t_decode_ms": compute_latency_stats(decode_times),
            "t_detect_ms": compute_latency_stats(detect_times),
            "t_track_analytics_ms": compute_latency_stats(track_analytics_times),
            "t_alpr_ms": compute_latency_stats(alpr_times),
            "t_draw_privacy_ms": compute_latency_stats(draw_privacy_times),
            "t_frame_total_async_ms": stats_total_async,
        },
    }


def evaluate_accuracy_parity(
    backend: str,
    device: str = "cuda",
    det_dev_dir: str | Path = "data/processed/vehicles/dev",
    plates_csv_path: str | Path = "data/eval/plates.csv",
) -> dict[str, float]:
    """Evaluate detection mAP and plate CER under the specified backend."""
    det_path = Path(det_dev_dir)
    img_dir = det_path / "images"
    lbl_dir = det_path / "labels"

    use_cuda = "cuda" in device and torch.cuda.is_available()
    dev_str = "cuda:0" if use_cuda else "cpu"
    use_half = backend in ("pytorch_fp16", "onnx_fp16", "tensorrt") and use_cuda

    # 1. Detection Evaluation
    det_model_file = (
        "models/yolo11s_thai_v2.onnx"
        if backend in ("onnx_fp32", "onnx_fp16") and Path("models/yolo11s_thai_v2.onnx").exists()
        else "models/yolo11s_thai_v2.pt"
    )

    map50 = 0.0
    map50_95 = 0.0
    if img_dir.exists() and Path(det_model_file).exists():
        det_model = YOLO(det_model_file, task="detect")
        image_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
        preds_dict: dict[str, list[tuple[int, float, list[float]]]] = {}
        gts_dict: dict[str, list[tuple[int, list[float]]]] = {}

        eval_images = image_files[:120] if len(image_files) > 120 else image_files

        for img_p in eval_images:
            img_id = img_p.stem
            preds_dict[img_id] = []
            gts_dict[img_id] = []

            try:
                with Image.open(img_p) as im:
                    w, h = im.size
            except Exception:
                w, h = 1920, 1080

            lbl_p = lbl_dir / f"{img_id}.txt"
            if lbl_p.exists():
                with open(lbl_p, encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                            x1 = (cx - bw / 2.0) * float(w)
                            y1 = (cy - bh / 2.0) * float(h)
                            x2 = (cx + bw / 2.0) * float(w)
                            y2 = (cy + bh / 2.0) * float(h)
                            gts_dict[img_id].append((cls_id, [x1, y1, x2, y2]))

            predict_kwargs: dict[str, Any] = {
                "source": str(img_p),
                "conf": 0.01,
                "iou": 0.99,
                "imgsz": 640,
                "device": dev_str,
                "verbose": False,
            }
            if use_half and not det_model_file.endswith(".onnx"):
                predict_kwargs["half"] = True
            results = det_model.predict(**predict_kwargs)
            b_list, s_list, c_list = [], [], []
            if results and len(results[0].boxes) > 0:
                for b in results[0].boxes:
                    c_id = int(b.cls.item())
                    if 0 <= c_id < len(TARGET_CLASSES):
                        b_list.append(b.xyxy[0].cpu().numpy().tolist())
                        s_list.append(float(b.conf.item()))
                        c_list.append(c_id)

            if b_list:
                kept = batched_nms(
                    np.array(b_list, dtype=np.float32),
                    np.array(s_list, dtype=np.float32),
                    np.array(c_list, dtype=np.int64),
                    iou_thr=0.65,
                )
                for k in kept:
                    preds_dict[img_id].append((c_list[k], s_list[k], b_list[k]))

        img_to_idx = {p.stem: idx for idx, p in enumerate(eval_images)}
        per_class_results = {}
        for cls_id in range(len(TARGET_CLASSES)):
            cls_name = TARGET_CLASSES[cls_id]
            p_boxes: list[list[float]] = []
            p_scores: list[float] = []
            p_imgs: list[int] = []
            gt_boxes_per_img: dict[int, np.ndarray] = {}
            total_gt = 0

            for img_id, gts in gts_dict.items():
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
            per_class_results[cls_name] = cls_metric

        m50, m50_95 = compute_map(per_class_results, ignore_empty_gt=False)
        map50 = float(round(m50, 4))
        map50_95 = float(round(m50_95, 4))

    # 2. Plate CER Evaluation
    plates_csv = Path(plates_csv_path)
    plate_cer = 0.0
    plate_em = 0.0

    if plates_csv.exists():
        records: list[dict[str, str]] = []
        with open(plates_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("split") == "dev":
                    records.append(row)

        crnn_onnx_wrapper: ONNXSessionWrapper | None = None
        crnn_pyt_model: Any | None = None

        if backend in ("onnx_fp32", "onnx_fp16"):
            fp16_name = "models/crnn_thai_v1_fp16.onnx"
            use_fp16_file = use_half and Path(fp16_name).exists()
            onnx_f = Path(fp16_name if use_fp16_file else "models/crnn_thai_v1.onnx")
            if onnx_f.exists():
                crnn_onnx_wrapper = ONNXSessionWrapper(onnx_f, device=dev_str, fp16=use_half)

        if crnn_onnx_wrapper is None and Path("models/crnn_thai_v1.pt").exists():
            num_classes = len(THAI_PLATE_CHARSET) + 1
            m = CRNN(num_classes=num_classes, in_channels=1, hidden_size=256)
            dev = torch.device(dev_str)
            m.load_state_dict(
                torch.load("models/crnn_thai_v1.pt", map_location=dev, weights_only=True)
            )
            if use_half:
                m = m.half()
            m.to(dev).eval()
            crnn_pyt_model = m

        preds = []
        targets = []
        for rec in records:
            top_p = Path(rec["top_band_path"])
            gt_plate = rec["plate_number"]
            targets.append((gt_plate, rec.get("province", "")))

            if not top_p.exists():
                preds.append(("", ""))
                continue

            top_data = np.fromfile(str(top_p), dtype=np.uint8)
            img = cv2.imdecode(top_data, cv2.IMREAD_COLOR)
            if img is None:
                preds.append(("", ""))
                continue

            top_tensor = preprocess_plate_band(img)

            if crnn_onnx_wrapper is not None:
                outs = crnn_onnx_wrapper.run(top_tensor.numpy())
                log_probs = torch.from_numpy(outs[0])
            elif crnn_pyt_model is not None:
                inp = top_tensor.to(dev)
                if use_half:
                    inp = inp.half()
                with torch.no_grad():
                    log_probs = crnn_pyt_model(inp).float().cpu()
            else:
                preds.append(("", ""))
                continue

            decoded = ctc_greedy_decode(log_probs, charset=THAI_PLATE_CHARSET)
            pred_text = normalize_plate_text(decoded[0]) if decoded else ""
            preds.append((pred_text, ""))

        if targets:
            report = evaluate_ocr_predictions(preds, targets)
            plate_cer = float(round(report.plate_cer, 4))
            plate_em = float(round(report.plate_exact_match, 4))

    return {
        "det_map50": map50,
        "det_map50_95": map50_95,
        "plate_cer": plate_cer,
        "plate_exact_match": plate_em,
    }


def main() -> None:
    """CLI for running pipeline latency benchmarks and accuracy verification."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Profile pipeline stages & hardware acceleration")
    parser.add_argument("--video", type=str, default="data/raw/scene_01_cctv/video.mp4")
    parser.add_argument("--scene-config", type=str, default="configs/scenes/scene_01_cctv.json")
    parser.add_argument("--pipeline-config", type=str, default="configs/pipeline.yaml")
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["pytorch_fp32", "pytorch_fp16", "onnx_fp32", "onnx_fp16"],
        help="List of backends to profile",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--benchmark-frames", type=int, default=300)
    parser.add_argument("--eval-accuracy", action="store_true")
    parser.add_argument("--all-scenes", action="store_true")
    parser.add_argument(
        "--output-json",
        type=str,
        default="docs/experiments/EXP-009-benchmark.json",
    )

    args = parser.parse_args()

    scene_pairs = []
    if args.all_scenes:
        scene_pairs = [
            ("data/raw/scene_01_cctv/video.mp4", "configs/scenes/scene_01_cctv.json"),
            ("data/raw/scene_02_gate/video.mp4", "configs/scenes/scene_02_gate.json"),
        ]
    else:
        scene_pairs = [(args.video, args.scene_config)]

    benchmark_runs: list[dict[str, Any]] = []

    for v_p, s_p in scene_pairs:
        for b_end in args.backends:
            logger.info("Running benchmark: backend=%s scene=%s", b_end, s_p)
            res = benchmark_single_config(
                video_path=v_p,
                scene_config_path=s_p,
                pipeline_config_path=args.pipeline_config,
                backend=b_end,
                device=args.device,
                warmup_frames=args.warmup_frames,
                benchmark_frames=args.benchmark_frames,
            )
            benchmark_runs.append(res)
            logger.info(
                "Completed %s (%s): FPS=%.2f, VRAM=%.2f MB",
                b_end,
                res["scene_id"],
                res["fps"],
                res["peak_vram_mb"],
            )

    accuracy_dict: dict[str, Any] = {}
    if args.eval_accuracy:
        for b_end in args.backends:
            logger.info("Evaluating accuracy parity for %s", b_end)
            acc = evaluate_accuracy_parity(backend=b_end, device=args.device)
            accuracy_dict[b_end] = acc
            logger.info(
                "%s Accuracy: mAP50=%.4f, CER=%.4f",
                b_end,
                acc["det_map50"],
                acc["plate_cer"],
            )

    final_report = {
        "device_requested": args.device,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "benchmarks": benchmark_runs,
        "accuracy_parity": accuracy_dict,
    }

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    print(f"Benchmark report saved to: {out_p}")


if __name__ == "__main__":
    main()

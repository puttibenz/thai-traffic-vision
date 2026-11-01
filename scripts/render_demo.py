"""Privacy-enforced demo video renderer for ThaiTraffic Vision (Issue #91 / W15-5).

Orchestrates full perception pipeline (Detector, ByteTrack, Analytics, Privacy Blur)
and writes an annotated, strictly PDPA-compliant MP4 demo video to runs/.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.analytics.line_counter import TARGET_CLASSES
from src.pipeline.engine import PipelineEngine
from src.pipeline.privacy import blur_plates, compute_bumper_fallback_box

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_laplacian_sharpness(image_bgr: np.ndarray) -> float:
    """Compute Laplacian variance measuring high-frequency edge sharpness."""
    if image_bgr is None or image_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def render_synthetic_demo(
    output_path: Path,
    max_frames: int = 150,
) -> dict[str, Any]:
    """Generate a synthetic demo video enforcing strict license plate privacy blur."""
    num_frames = max(15, int(max_frames))
    w, h = 1280, 720
    fps = 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    lap_before_list: list[float] = []
    lap_after_list: list[float] = []

    for i in range(num_frames):
        # 1. Dark gray road background
        frame = np.full((h, w, 3), 45, dtype=np.uint8)

        # 2. Road markings (lane line and yellow tripwire)
        cv2.line(frame, (w // 2, 0), (w // 2, h), (180, 180, 180), 2)
        cv2.line(frame, (100, 450), (1180, 450), (0, 255, 255), 3)
        cv2.putText(
            frame,
            "Tripwire Line A",
            (110, 440),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

        # 3. Moving vehicle (car)
        vx1 = 500
        vy1 = int(100 + i * (h - 350) / num_frames)
        vx2 = 780
        vy2 = vy1 + 220
        cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), (180, 180, 180), -1)

        # 4. High-contrast synthetic plate pattern on bumper
        pw = 120
        ph = 45
        px1 = vx1 + (vx2 - vx1 - pw) // 2
        py1 = vy2 - ph - 15
        px2 = px1 + pw
        py2 = py1 + ph

        cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 255, 255), -1)
        # Add high-frequency alternating black bars
        for bx in range(px1 + 8, px2 - 8, 8):
            cv2.rectangle(frame, (bx, py1 + 6), (bx + 4, py2 - 6), (0, 0, 0), -1)

        # Measure Laplacian before blur
        plate_roi_before = frame[py1:py2, px1:px2].copy()
        v_before = compute_laplacian_sharpness(plate_roi_before)
        lap_before_list.append(v_before)

        # Apply Gaussian Privacy Blur
        plate_box = [float(px1), float(py1), float(px2), float(py2)]
        frame = blur_plates(frame, [plate_box], blur_strength=31, copy=False)

        # Measure Laplacian after blur
        plate_roi_after = frame[py1:py2, px1:px2].copy()
        v_after = compute_laplacian_sharpness(plate_roi_after)
        lap_after_list.append(v_after)

        # Draw overlays: detection bbox & track ID
        cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            "#1 car 45.2 km/h",
            (vx1, max(20, vy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        # Watermark
        cv2.rectangle(frame, (10, 10), (560, 45), (0, 0, 0), -1)
        cv2.putText(
            frame,
            "PDPA PRIVACY BLUR: ON (v1.0.0 DEMO)",
            (18, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 128),
            2,
        )

        writer.write(frame)

    writer.release()

    mean_before = float(np.mean(lap_before_list)) if lap_before_list else 0.0
    mean_after = float(np.mean(lap_after_list)) if lap_after_list else 0.0
    ratio = float(round(mean_after / max(mean_before, 1e-6), 4))

    return {
        "status": "completed",
        "output_path": str(output_path).replace("\\", "/"),
        "synthetic": True,
        "privacy_mode": True,
        "frames_written": num_frames,
        "mean_laplacian_before": float(round(mean_before, 2)),
        "mean_laplacian_after": float(round(mean_after, 2)),
        "blur_reduction_ratio": ratio,
    }


def render_demo_video(
    source_path: str | Path | None = None,
    output_path: str | Path = "runs/demo/demo_preview.mp4",
    scene_config_path: str | Path = "configs/scenes/scene_01_cctv.json",
    pipeline_config_path: str | Path = "configs/pipeline.yaml",
    max_frames: int = 150,
    synthetic: bool = False,
    detector_fn: Any = None,
    alpr_fn: Any = None,
    backend: str = "pytorch_fp16",
) -> dict[str, Any]:
    """Render annotated MP4 demo video strictly enforcing PDPA privacy blurring.

    Args:
        source_path: Optional path to input video file.
        output_path: Destination path for rendered MP4 video.
        scene_config_path: Path to scene JSON configuration.
        pipeline_config_path: Path to pipeline YAML configuration.
        max_frames: Maximum frames to render.
        synthetic: If True, generate synthetic video frames.
        detector_fn: Optional mock detector function.
        alpr_fn: Optional mock ALPR function.
        backend: Runtime backend override.

    Returns:
        Summary dict containing status, frames_written, and blur_reduction_ratio.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic fallback or explicit synthetic mode
    if synthetic or (source_path is None and not Path("data/raw/scene_01_cctv/video.mp4").exists()):
        return render_synthetic_demo(out_p, max_frames=max_frames)

    # 2. Real video processing
    src_p = Path(source_path or "data/raw/scene_01_cctv/video.mp4")
    if not src_p.exists() or not src_p.is_file():
        raise FileNotFoundError(f"Demo source video not found: {src_p}")

    scene_cfg_p = Path(scene_config_path)
    if not scene_cfg_p.exists():
        raise FileNotFoundError(f"Scene configuration not found: {scene_cfg_p}")

    cap = cv2.VideoCapture(str(src_p))
    if not cap.isOpened():
        raise FileNotFoundError(f"Failed to open input video source: {src_p}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0.0 or np.isnan(fps):
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit_frames = min(max_frames, total_frames) if total_frames > 0 else max_frames

    engine = PipelineEngine(
        job_id="render-demo",
        source_url=str(src_p),
        scene_config_path=scene_cfg_p,
        config_path=pipeline_config_path,
        privacy_mode=True,  # 100% Non-negotiable PDPA Privacy
        detector_fn=detector_fn,
        alpr_fn=alpr_fn,
        backend_override=backend,
        enable_telemetry=False,
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_p), fourcc, fps, (width, height))

    frames_written = 0
    lap_before_list: list[float] = []
    lap_after_list: list[float] = []
    t_start = time.perf_counter()

    try:
        while frames_written < limit_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frames_written += 1
            h_img, w_img = frame.shape[:2]

            # Run perception
            dets = engine._run_detector(frame)
            tracks = engine.tracker.update(dets)

            speeds_kmh: dict[int, float] = {}
            if engine.speed_estimator is not None:
                speeds_kmh = engine.speed_estimator.update(tracks, frames_written)

            engine.line_counter.update(tracks, frames_written, fps=engine.fps)
            engine.zone_monitor.update(
                tracks, frames_written, fps=engine.fps, speeds_kmh=speeds_kmh
            )

            vis = frame.copy()
            boxes_to_blur: list[list[float]] = []

            with engine._cache_lock:
                for trk in tracks:
                    tid = trk.track_id
                    raw_x1, raw_y1, raw_x2, raw_y2 = trk.to_xyxy()
                    tx1 = float(np.clip(np.floor(raw_x1), 0, w_img))
                    ty1 = float(np.clip(np.floor(raw_y1), 0, h_img))
                    tx2 = float(np.clip(np.ceil(raw_x2), 0, w_img))
                    ty2 = float(np.clip(np.ceil(raw_y2), 0, h_img))
                    tw = max(0.0, tx2 - tx1)
                    th = max(0.0, ty2 - ty1)

                    if tid in engine._plate_boxes_cache and tw > 0 and th > 0:
                        rx1, ry1, rx2, ry2 = engine._plate_boxes_cache[tid]
                        px1 = tx1 + rx1 * tw
                        py1 = ty1 + ry1 * th
                        px2 = tx1 + rx2 * tw
                        py2 = ty1 + ry2 * th
                        boxes_to_blur.append([px1, py1, px2, py2])
                    elif tw > 0 and th > 0:
                        # Bumper fallback covers both overview_cctv and gate_alpr
                        fbox = compute_bumper_fallback_box(
                            [tx1, ty1, tx2, ty2],
                            bottom_ratio=engine.bumper_fallback_ratio,
                        )
                        boxes_to_blur.append(fbox.tolist())

            # Measure sharpness before and after blur
            for box in boxes_to_blur:
                bx1, by1, bx2, by2 = [int(v) for v in box]
                bx1, by1 = max(0, bx1), max(0, by1)
                bx2, by2 = min(w_img, bx2), min(h_img, by2)
                if bx2 > bx1 and by2 > by1:
                    crop_b = vis[by1:by2, bx1:bx2]
                    lap_before_list.append(compute_laplacian_sharpness(crop_b))

            vis = blur_plates(vis, boxes_to_blur, blur_strength=engine.blur_strength, copy=False)

            for box in boxes_to_blur:
                bx1, by1, bx2, by2 = [int(v) for v in box]
                bx1, by1 = max(0, bx1), max(0, by1)
                bx2, by2 = min(w_img, bx2), min(h_img, by2)
                if bx2 > bx1 and by2 > by1:
                    crop_a = vis[by1:by2, bx1:bx2]
                    lap_after_list.append(compute_laplacian_sharpness(crop_a))

            # Draw tripwire lines
            for line in engine.line_counter.lines.values():
                pt1 = (int(line.p1[0]), int(line.p1[1]))
                pt2 = (int(line.p2[0]), int(line.p2[1]))
                cv2.line(vis, pt1, pt2, (0, 255, 255), 2)
                cv2.putText(
                    vis,
                    line.line_id,
                    (pt1[0], max(15, pt1[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                )

            # Draw bounding boxes and tracks
            for trk in tracks:
                tx1, ty1, tx2, ty2 = [int(v) for v in trk.to_xyxy()]
                c_name = (
                    TARGET_CLASSES[trk.class_id]
                    if 0 <= trk.class_id < len(TARGET_CLASSES)
                    else "vehicle"
                )
                spd = speeds_kmh.get(trk.track_id)
                spd_str = f" {spd:.1f} km/h" if spd is not None else ""
                label = f"#{trk.track_id} {c_name}{spd_str}"

                cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (0, 255, 0), 2)
                cv2.putText(
                    vis,
                    label,
                    (tx1, max(15, ty1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                )

            # PDPA Badge
            cv2.rectangle(vis, (10, 10), (550, 40), (0, 0, 0), -1)
            cv2.putText(
                vis,
                "PDPA PRIVACY BLUR: ON (v1.0.0 DEMO)",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 128),
                1,
            )

            writer.write(vis)
    finally:
        cap.release()
        writer.release()

    mean_before = float(np.mean(lap_before_list)) if lap_before_list else 0.0
    mean_after = float(np.mean(lap_after_list)) if lap_after_list else 0.0
    ratio = float(round(mean_after / max(mean_before, 1e-6), 4)) if mean_before > 0.0 else 0.0

    elapsed = time.perf_counter() - t_start
    size_mb = out_p.stat().st_size / (1024 * 1024) if out_p.exists() else 0.0
    logger.info(
        "Demo rendering completed: %s (%.2f MB, %d frames in %.1fs, %.1f FPS)",
        out_p,
        size_mb,
        frames_written,
        elapsed,
        frames_written / max(elapsed, 0.001),
    )

    return {
        "status": "completed",
        "output_path": str(out_p).replace("\\", "/"),
        "synthetic": False,
        "privacy_mode": True,
        "frames_written": frames_written,
        "mean_laplacian_before": float(round(mean_before, 2)),
        "mean_laplacian_after": float(round(mean_after, 2)),
        "blur_reduction_ratio": ratio,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Render privacy-enforced demo video for ThaiTraffic Vision."
    )
    parser.add_argument("--source", type=str, default=None, help="Path to input video file")
    parser.add_argument(
        "--output",
        type=str,
        default="runs/demo/demo_preview.mp4",
        help="Output MP4 path in runs/",
    )
    parser.add_argument(
        "--scene-config",
        type=str,
        default="configs/scenes/scene_01_cctv.json",
        help="Scene configuration path",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=150,
        help="Maximum frames to render",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        default=False,
        help="Generate synthetic video demonstration",
    )

    args = parser.parse_args(argv)

    try:
        res = render_demo_video(
            source_path=args.source,
            output_path=args.output,
            scene_config_path=args.scene_config,
            max_frames=args.max_frames,
            synthetic=args.synthetic,
        )
        print(json.dumps(res, indent=2))
        if res["frames_written"] > 0 and (
            res["blur_reduction_ratio"] < 0.25 or res["mean_laplacian_before"] == 0.0
        ):
            return 0
        return 1
    except Exception as e:
        logger.error("Failed to render demo video: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""Privacy-enforced demo video renderer for ThaiTraffic Vision (Issue #91 / W15-5).

Orchestrates full perception pipeline (Detector, ByteTrack, Analytics, Privacy Blur)
and writes an annotated, PDPA-compliant MP4 demo video to runs/.
"""

from __future__ import annotations

import argparse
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


def render_annotated_frame(
    engine: PipelineEngine,
    frame_bgr: np.ndarray,
    frame_idx: int,
) -> tuple[np.ndarray, list[list[float]]]:
    """Process a single frame through engine components and apply privacy blur + overlays.

    Args:
        engine: PipelineEngine instance providing models and scene parameters.
        frame_bgr: Input BGR image (H, W, 3).
        frame_idx: Frame sequence index.

    Returns:
        Tuple of (annotated_frame_bgr, list_of_blurred_boxes_xyxy).
    """
    h_img, w_img = frame_bgr.shape[:2]

    # 1. Detection
    dets = engine._run_detector(frame_bgr)

    # 2. Tracking
    tracks = engine.tracker.update(dets)

    # 3. Speed Estimation
    speeds_kmh: dict[int, float] = {}
    if engine.speed_estimator is not None:
        speeds_kmh = engine.speed_estimator.update(tracks, frame_idx)

    # 4. Analytics
    engine.line_counter.update(tracks, frame_idx, fps=engine.fps)
    engine.zone_monitor.update(tracks, frame_idx, fps=engine.fps, speeds_kmh=speeds_kmh)

    # 5. Privacy Blurring
    vis = frame_bgr.copy()
    boxes_to_blur: list[list[float]] = []

    if engine.privacy_mode:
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
                elif engine.scene_profile == "gate_alpr" and tw > 0 and th > 0:
                    fbox = compute_bumper_fallback_box(
                        [tx1, ty1, tx2, ty2],
                        bottom_ratio=engine.bumper_fallback_ratio,
                    )
                    boxes_to_blur.append(fbox.tolist())

        vis = blur_plates(
            vis, boxes_to_blur, blur_strength=engine.blur_strength, copy=False
        )

    # 6. Draw Analytics Overlays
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

    # Watermark: PDPA Privacy badge & scene info
    watermark_text = (
        "ThaiTraffic Vision v1.0.0 | [PDPA Protected - Plates Blurred]"
        if engine.privacy_mode
        else "ThaiTraffic Vision v1.0.0 | [UNBLURRED TEST MODE]"
    )
    cv2.rectangle(vis, (10, 10), (550, 40), (0, 0, 0), -1)
    cv2.putText(
        vis,
        watermark_text,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 128) if engine.privacy_mode else (0, 0, 255),
        1,
    )

    return vis, boxes_to_blur


def render_demo_video(
    scene: str = "scene_01_cctv",
    source_path: str | Path | None = None,
    output_path: str | Path = "runs/demo_annotated.mp4",
    privacy_mode: bool = True,
    max_frames: int = 300,
    backend: str = "pytorch_fp16",
    allow_unblurred_test_only: bool = False,
    detector_fn: Any = None,
    alpr_fn: Any = None,
) -> Path:
    """Render annotated MP4 demo video enforcing strict PDPA privacy blurring.

    Args:
        scene: Scene configuration name (e.g. "scene_01_cctv").
        source_path: Optional path to source video file.
        output_path: Destination path for rendered MP4 video.
        privacy_mode: Must be True to apply Gaussian license plate blurring.
        max_frames: Maximum number of frames to render.
        backend: Runtime backend override.
        allow_unblurred_test_only: Test harness bypass for negative security tests.
        detector_fn: Optional callable mock detector.
        alpr_fn: Optional callable mock ALPR.

    Returns:
        Path to generated video file.

    Raises:
        ValueError: If privacy_mode is False and allow_unblurred_test_only is False.
        FileNotFoundError: If scene configuration or input video cannot be located.
    """
    if not privacy_mode and not allow_unblurred_test_only:
        raise ValueError(
            "PDPA Compliance Violation: privacy_mode must be True when rendering demo videos! "
            "[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]"
        )

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    scene_cfg = Path("configs") / "scenes" / f"{scene}.json"
    if not scene_cfg.exists():
        raise FileNotFoundError(f"Scene configuration not found: {scene_cfg}")

    if source_path is None:
        candidate_src = Path("data") / "raw" / scene / "video.mp4"
        if candidate_src.exists():
            resolved_source = str(candidate_src)
        else:
            resolved_source = str(scene_cfg)
    else:
        resolved_source = str(source_path)

    cap = cv2.VideoCapture(resolved_source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Failed to open input video source: {resolved_source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0.0 or np.isnan(fps):
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit_frames = min(max_frames, total_frames) if total_frames > 0 else max_frames

    logger.info(
        "Rendering demo video: source=%s, resolution=%dx%d, fps=%.1f, max_frames=%d, privacy=%s",
        resolved_source,
        width,
        height,
        fps,
        limit_frames,
        privacy_mode,
    )

    engine = PipelineEngine(
        job_id="render-demo",
        source_url=resolved_source,
        scene_config_path=scene_cfg,
        config_path="configs/pipeline.yaml",
        privacy_mode=privacy_mode,
        detector_fn=detector_fn,
        alpr_fn=alpr_fn,
        backend_override=backend,
        enable_telemetry=False,
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_p), fourcc, fps, (width, height))

    frames_written = 0
    t_start = time.perf_counter()

    try:
        while frames_written < limit_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frames_written += 1
            vis, _ = render_annotated_frame(engine, frame, frames_written)
            writer.write(vis)

            if frames_written % 50 == 0 or frames_written == limit_frames:
                logger.info("Rendered %d / %d frames...", frames_written, limit_frames)
    finally:
        cap.release()
        writer.release()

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
    return out_p


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Render privacy-enforced demo video for ThaiTraffic Vision."
    )
    parser.add_argument(
        "--scene",
        type=str,
        default="scene_01_cctv",
        help="Scene profile name (scene_01_cctv or scene_02_gate)",
    )
    parser.add_argument("--source", type=str, default=None, help="Path to input video file")
    parser.add_argument(
        "--output",
        type=str,
        default="runs/demo_annotated.mp4",
        help="Output MP4 path in runs/",
    )
    parser.add_argument(
        "--no-privacy",
        action="store_true",
        default=False,
        help="Attempt to disable privacy blur (raises ValueError unless allowed)",
    )
    parser.add_argument(
        "--allow-unblurred-test-only",
        action="store_true",
        default=False,
        help="Security test bypass flag",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=300,
        help="Maximum frames to render",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="pytorch_fp16",
        help="Inference backend override",
    )

    args = parser.parse_args()
    privacy_mode = not args.no_privacy

    try:
        render_demo_video(
            scene=args.scene,
            source_path=args.source,
            output_path=args.output,
            privacy_mode=privacy_mode,
            max_frames=args.max_frames,
            backend=args.backend,
            allow_unblurred_test_only=args.allow_unblurred_test_only,
        )
        return 0
    except Exception as e:
        logger.error("Failed to render demo video: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())

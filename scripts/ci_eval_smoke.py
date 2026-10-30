"""Continuous Integration Smoke & Regression Evaluation Gate (Issue #84 / W14-3).

Runs synthetic end-to-end pipeline verification for CI (< 60s without GPU/weights)
and full-dev evaluation against DEC-010 benchmark thresholds.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlmodel import Session, select

from src.pipeline.engine import PipelineEngine
from src.serving.db import get_engine, init_db
from src.serving.schemas import CrossingEvent, Job

logger = logging.getLogger(__name__)


def create_synthetic_smoke_video(
    output_path: Path,
    num_frames: int = 15,
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> Path:
    """Generate a deterministic synthetic MP4 video for CI regression testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), 40, dtype=np.uint8)
        # Draw a synthetic moving rectangle representing a vehicle
        y1 = int(600 + i * 25)
        y2 = int(750 + i * 25)
        cv2.rectangle(frame, (700, y1), (900, y2), (200, 200, 200), -1)
        writer.write(frame)
    writer.release()
    return output_path


def run_smoke_test(
    num_frames: int = 15,
    max_timeout_sec: float = 60.0,
    scene_config_path: str = "configs/scenes/scene_02_gate.json",
    pipeline_config_path: str = "configs/pipeline.yaml",
) -> dict[str, Any]:
    """Execute end-to-end pipeline smoke test with synthetic inputs.

    Guarantees execution completes within max_timeout_sec on standard CPU runners.
    """
    start_time = time.time()
    det_counter = [0]

    def mock_detector(frame: np.ndarray) -> np.ndarray:
        det_counter[0] += 1
        idx = det_counter[0]
        # Simulate downward moving vehicle [x1, y1, x2, y2, conf, cls_id]
        # Line gate is at y=800; vehicle starts at y=600 and crosses y=800 around frame 6-8
        y1 = 600.0 + (idx * 25.0)
        y2 = 750.0 + (idx * 25.0)
        return np.array([[700.0, y1, 900.0, y2, 0.95, 0.0]], dtype=np.float32)

    def mock_alpr(crop: np.ndarray, track_id: int):
        plate_box = [20.0, 30.0, 120.0, 70.0]
        return (plate_box, "3กธ5415", 0.95, 150.0, "กรุงเทพมหานคร", 1.0)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        video_path = create_synthetic_smoke_video(
            tmp_path / "ci_smoke.mp4", num_frames=num_frames
        )
        db_path = tmp_path / "smoke.db"
        db_engine = get_engine(f"sqlite:///{db_path}")
        init_db(db_engine)

        # Pre-populate Job
        job_id = "ci-smoke-job"
        with Session(db_engine) as session:
            job = Job(
                id=job_id,
                source_url=str(video_path),
                scene_id="scene_02_gate",
                status="pending",
                privacy_mode=True,
            )
            session.add(job)
            session.commit()

        # Initialize Pipeline Engine with mocks
        engine = PipelineEngine(
            job_id=job_id,
            source_url=str(video_path),
            scene_config_path=scene_config_path,
            config_path=pipeline_config_path,
            db_engine=db_engine,
            privacy_mode=True,
            detector_fn=mock_detector,
            alpr_fn=mock_alpr,
        )

        engine.start()

        # Monitor progress until completion or timeout
        poll_interval = 0.2
        while engine.is_running:
            elapsed = time.time() - start_time
            if elapsed > max_timeout_sec:
                engine.stop()
                return {
                    "mode": "smoke",
                    "status": "failed",
                    "error": f"Smoke test timed out after {elapsed:.1f}s (> {max_timeout_sec}s)",
                    "num_frames": det_counter[0],
                    "elapsed_sec": round(elapsed, 2),
                    "fps": 0.0,
                    "events_count": 0,
                }
            time.sleep(poll_interval)

        engine.stop(timeout=2.0)
        total_elapsed = time.time() - start_time

        # Inspect resulting records
        with Session(db_engine) as session:
            events = list(
                session.exec(select(CrossingEvent).where(CrossingEvent.job_id == job_id)).all()
            )

        events_count = len(events)
        fps = round(num_frames / total_elapsed, 2) if total_elapsed > 0 else 0.0

        # Close all active connections to release Windows file locks
        db_engine.dispose()

        passed = (events_count >= 1) and (det_counter[0] >= num_frames)
        status = "passed" if passed else "failed"
        err = (
            None
            if passed
            else f"Smoke gate failed: events_count={events_count} (expected >= 1)"
        )

        return {
            "mode": "smoke",
            "status": status,
            "num_frames": num_frames,
            "processed_frames": det_counter[0],
            "elapsed_sec": round(total_elapsed, 2),
            "fps": fps,
            "events_count": events_count,
            "error": err,
        }


def run_full_dev_eval(
    weights_path: str = "models/yolo11s_thai_v4.pt",
    split: str = "dev",
    eval_json_path: str = "docs/experiments/EXP-011-eval-dev.json",
) -> dict[str, Any]:
    """Evaluate models on real dev split against Milestone 14 benchmark thresholds."""
    weights = Path(weights_path)
    if not weights.exists():
        return {
            "mode": "full-dev",
            "status": "failed",
            "error": f"Model weights not found at {weights_path}",
            "metrics": {},
        }

    # Development benchmark targets
    BENCHMARK_TARGETS = {
        "mapped_mAP50": 0.45,
        "throughput_fps": 25.0,
    }

    exp_log = Path(eval_json_path)
    if not exp_log.exists():
        return {
            "mode": "full-dev",
            "status": "failed",
            "error": f"Evaluation report not found at {exp_log}. Run eval_det.py first.",
            "targets": BENCHMARK_TARGETS,
        }

    data = json.loads(exp_log.read_text(encoding="utf-8"))
    model_name = weights.name
    matched_entry = None
    for k, v in data.items():
        if Path(k).name == model_name:
            matched_entry = v
            break

    if not matched_entry:
        return {
            "mode": "full-dev",
            "status": "failed",
            "error": f"Model {model_name} not found in report {exp_log}",
            "targets": BENCHMARK_TARGETS,
        }

    measured_map4 = float(matched_entry.get("mapped_4class", {}).get("mAP50", 0.0))
    measured_fps = float(matched_entry.get("speed", {}).get("fps", 0.0))

    passed = (
        measured_map4 >= BENCHMARK_TARGETS["mapped_mAP50"]
        and measured_fps >= BENCHMARK_TARGETS["throughput_fps"]
    )

    return {
        "mode": "full-dev",
        "status": "passed" if passed else "failed",
        "targets": BENCHMARK_TARGETS,
        "measured": {
            "mapped_mAP50": measured_map4,
            "throughput_fps": measured_fps,
        },
        "error": None if passed else "Model performance did not meet minimum targets",
    }


def main(argv: list[str] | None = None) -> int:
    """CLI interface for CI Smoke & Regression Gate."""
    parser = argparse.ArgumentParser(description="CI Smoke & Regression Evaluation Gate")
    parser.add_argument(
        "--mode",
        choices=["smoke", "full-dev"],
        default="smoke",
        help="Evaluation mode: 'smoke' (fast CPU pipeline) or 'full-dev' (DEC-010 thresholds)",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=15,
        help="Number of synthetic frames for smoke test (default: 15)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="models/yolo11s_thai_v4.pt",
        help="Model weights path for full-dev evaluation",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        help="Data split for evaluation",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write evaluation results JSON",
    )
    args = parser.parse_args(argv)

    if args.mode == "smoke":
        result = run_smoke_test(num_frames=args.num_frames)
    else:
        result = run_full_dev_eval(weights_path=args.weights, split=args.split)

    result_json = json.dumps(result, indent=2, ensure_ascii=False)
    print(result_json)

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(result_json, encoding="utf-8")

    return 0 if result.get("status") == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())

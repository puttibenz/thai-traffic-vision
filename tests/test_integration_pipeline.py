"""End-to-end integration tests for video pipeline, API, and RTSP helper (Issue #69 / W12-6)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from scripts.simulate_rtsp import (
    build_ffmpeg_rtsp_cmd,
    check_rtsp_prerequisites,
)
from scripts.simulate_rtsp import (
    main as rtsp_main,
)
from src.pipeline.engine import PipelineEngine
from src.serving.app import create_app


def create_e2e_video(path: Path, num_frames: int = 15, w: int = 1920, h: int = 1080) -> Path:
    """Create a deterministic test video file."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    for _ in range(num_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_simulate_rtsp_helpers(tmp_path: Path) -> None:
    """Test RTSP simulation command constructor and prerequisites."""
    prereqs = check_rtsp_prerequisites()
    assert "ffmpeg" in prereqs
    assert "mediamtx" in prereqs

    video_file = create_e2e_video(tmp_path / "rtsp_sample.mp4", num_frames=5)
    cmd = build_ffmpeg_rtsp_cmd(video_file, "rtsp://localhost:8554/traffic")
    assert cmd[0] == "ffmpeg"
    assert cmd[-1] == "rtsp://localhost:8554/traffic"

    with pytest.raises(FileNotFoundError):
        build_ffmpeg_rtsp_cmd("non_existent_file.mp4")

    # Test dry-run CLI execution
    exit_code = rtsp_main(["--video", str(video_file), "--dry-run"])
    assert exit_code == 0


def test_full_pipeline_api_integration(tmp_path: Path) -> None:
    """Complete End-to-End integration test across Reader, Engine, ALPR, DB, and API."""
    video_path = create_e2e_video(tmp_path / "e2e_flow.mp4", num_frames=15)
    db_file = tmp_path / "e2e_traffic.db"
    db_url = f"sqlite:///{db_file}"

    # Detector simulates vehicle moving downward across line_gate (y=800 in scene_02_gate)
    det_counter = [0]

    def mock_detector(frame: np.ndarray) -> np.ndarray:
        det_counter[0] += 1
        idx = det_counter[0]
        # Box [x1, y1, x2, y2, score, class_id]
        # Vehicle box: x from 700 to 900 (w=200), y from 600+idx*25 to 750+idx*25 (h=150)
        y1 = 600.0 + idx * 25.0
        y2 = 750.0 + idx * 25.0
        return np.array([[700.0, y1, 900.0, y2, 0.95, 0.0]], dtype=np.float32)

    def mock_alpr(crop: np.ndarray, track_id: int):
        plate_box = [20.0, 30.0, 120.0, 70.0]
        return (plate_box, "3กธ5415", 0.95, 150.0, "กรุงเทพมหานคร", 1.0)

    def custom_engine_factory(**kwargs):
        kwargs["detector_fn"] = mock_detector
        kwargs["alpr_fn"] = mock_alpr
        return PipelineEngine(**kwargs)

    app = create_app(
        db_url=db_url,
        pipeline_config_path="configs/pipeline.yaml",
        scenes_dir="configs/scenes",
        engine_factory=custom_engine_factory,
    )
    client = TestClient(app)

    # 1. Start Job
    res_job = client.post(
        "/v1/jobs",
        json={
            "source_url": str(video_path),
            "scene_id": "scene_02_gate",
            "privacy_mode": True,
        },
    )
    assert res_job.status_code == 201
    job_id = res_job.json()["id"]

    # 2. Verify MJPEG stream produces valid multipart JPEG frames
    res_stream = client.get(f"/v1/stream/{job_id}?max_frames=2")
    assert res_stream.status_code == 200
    assert "multipart/x-mixed-replace" in res_stream.headers["content-type"]
    assert b"--frame" in res_stream.content
    assert b"\xff\xd8" in res_stream.content

    # 3. Wait for video ingestion to complete
    max_wait = 5.0
    start_t = time.time()
    while time.time() - start_t < max_wait:
        res_stat = client.get(f"/v1/jobs/{job_id}")
        if res_stat.json()["status"] in ("completed", "failed"):
            break
        time.sleep(0.3)

    # Stop job cleanly if still active
    client.delete(f"/v1/jobs/{job_id}")

    # 4. Verify line crossing events
    res_events = client.get(f"/v1/events?job_id={job_id}")
    assert res_events.status_code == 200
    events = res_events.json()
    assert len(events) >= 1
    crossing = [ev for ev in events if ev["event_type"] == "crossing"]
    assert len(crossing) >= 1
    assert crossing[0]["line_id"] == "line_gate"

    # 5. Verify plate reading consensus
    res_plates = client.get("/v1/plates?q=3กธ")
    assert res_plates.status_code == 200
    plates = res_plates.json()
    assert len(plates) >= 1
    assert plates[0]["plate_text"] == "3กธ5415"
    assert plates[0]["province"] == "กรุงเทพมหานคร"
    assert plates[0]["is_valid_format"] is True

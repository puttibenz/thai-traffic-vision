"""Unit and parity tests for pipeline telemetry and observability (Issue #87 / W15-1)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from src.pipeline.engine import PipelineEngine
from src.pipeline.telemetry import (
    FrameTraceRecord,
    TelemetryRecorder,
    read_recent_traces_from_file,
)
from src.serving.app import create_app
from src.serving.db import get_engine, init_db
from src.serving.schemas import CrossingEvent


def create_test_video(path: Path, num_frames: int = 10, w: int = 640, h: int = 480) -> Path:
    """Create a lightweight synthetic MP4 test video."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    for _ in range(num_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_record_schema_10_keys() -> None:
    """Verify that FrameTraceRecord strictly adheres to the 10-key contract."""
    record = FrameTraceRecord(
        job_id="job-test-schema",
        frame_idx=10,
        timestamp=1700000000.0,
        stage_durations={
            "decode_ms": 2.5,
            "detect_ms": 14.2,
            "track_analytics_ms": 3.1,
            "alpr_ms": 18.0,
            "blur_ms": 1.2,
            "total_ms": 39.0,
        },
        fps=25.64,
        reader_queue_depth=1,
        alpr_queue_depth=2,
        active_tracks=3,
        dropped_frames=0,
    )

    data = record.to_dict()
    expected_top_keys = {
        "job_id",
        "frame_idx",
        "timestamp",
        "stage_durations",
        "fps",
        "reader_queue_depth",
        "alpr_queue_depth",
        "queue_depth",
        "active_tracks",
        "dropped_frames",
    }
    assert set(data.keys()) == expected_top_keys

    expected_stage_keys = {
        "decode_ms",
        "detect_ms",
        "track_analytics_ms",
        "alpr_ms",
        "blur_ms",
        "total_ms",
    }
    assert set(data["stage_durations"].keys()) == expected_stage_keys

    # Backward compatibility alias
    assert data["queue_depth"] == data["reader_queue_depth"] + data["alpr_queue_depth"]


def test_telemetry_recorder_disabled_zero_overhead(tmp_path: Path) -> None:
    """Verify disabled telemetry returns None with zero file I/O overhead."""
    trace_path = tmp_path / "disabled.jsonl"
    rec = TelemetryRecorder(trace_path=trace_path, enabled=False)

    res = rec.record_frame(
        job_id="job-disabled",
        frame_idx=1,
        timestamp=0.1,
        stage_durations={"decode_ms": 1.0, "total_ms": 10.0},
    )
    assert res is None
    rec.flush()
    assert not trace_path.exists()
    assert rec.get_recent() == []


def test_telemetry_edge_cases_and_corrupted_jsonl(tmp_path: Path) -> None:
    """Verify handling of NaNs, negative times, missing fields, and corrupted lines."""
    trace_path = tmp_path / "corrupted.jsonl"
    rec = TelemetryRecorder(trace_path=trace_path, enabled=True, flush_every_n=1)

    # Empty durations, NaN, and negative values
    record = rec.record_frame(
        job_id="job-edge",
        frame_idx=-5,
        timestamp=-1.0,
        stage_durations={"decode_ms": -10.0, "detect_ms": float("nan")},
        reader_queue_depth=-2,
    )
    assert record is not None
    assert record["frame_idx"] == 0
    assert record["timestamp"] == 0.0
    assert record["stage_durations"]["decode_ms"] == 0.0
    assert record["stage_durations"]["detect_ms"] == 0.0
    assert record["reader_queue_depth"] == 0

    # Inject corrupted line into file
    with open(trace_path, mode="a", encoding="utf-8") as f:
        f.write("corrupted_json_garbage_line\n")
        f.write(json.dumps({"valid_json": "but_missing_job_id"}) + "\n")

    # Read back: should gracefully skip corrupt lines
    traces = read_recent_traces_from_file(trace_path, limit=100)
    assert len(traces) == 1
    assert traces[0]["job_id"] == "job-edge"


def test_circular_buffer_capacity(tmp_path: Path) -> None:
    """Verify that in-memory ring buffer evicts oldest records when capacity is reached."""
    trace_file = tmp_path / "traces.jsonl"
    rec = TelemetryRecorder(
        trace_path=trace_file,
        enabled=True,
        flush_every_n=100,
        max_memory_records=10,
    )

    for i in range(1, 16):
        rec.record_frame(
            job_id="job-ring",
            frame_idx=i,
            timestamp=float(i),
            stage_durations={"decode_ms": 1.0, "detect_ms": 10.0, "total_ms": 11.0},
        )

    records = rec.get_recent(limit=100)
    assert len(records) == 10
    assert records[0]["frame_idx"] == 6
    assert records[-1]["frame_idx"] == 15

    subset = rec.get_recent(limit=3)
    assert len(subset) == 3
    assert subset[-1]["frame_idx"] == 15


def test_jsonl_flush_and_append(tmp_path: Path) -> None:
    """Verify JSONL persistence, auto-flush, and appending without corruption."""
    trace_file = tmp_path / "runs" / "traces.jsonl"
    rec = TelemetryRecorder(
        trace_path=trace_file,
        enabled=True,
        flush_every_n=5,
        max_memory_records=100,
    )

    for i in range(1, 13):
        rec.record_frame(
            job_id="job-flush",
            frame_idx=i,
            timestamp=100.0 + i,
            stage_durations={"decode_ms": 1.0, "total_ms": 10.0},
        )

    assert trace_file.exists()
    lines_initial = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines_initial) == 10

    rec.flush()
    lines_after = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines_after) == 12

    for line in lines_after:
        parsed = json.loads(line)
        assert "job_id" in parsed
        assert "frame_idx" in parsed
        assert "stage_durations" in parsed

    recent_read = read_recent_traces_from_file(trace_file, limit=5, job_id="job-flush")
    assert len(recent_read) == 5
    assert recent_read[-1]["frame_idx"] == 12


def test_engine_telemetry_parity_and_instrumentation(tmp_path: Path) -> None:
    """Parity Test: Prove that telemetry produces pixel-identical frames and equal events."""
    video_path = create_test_video(tmp_path / "parity.mp4", num_frames=8)

    # 1. Run with telemetry OFF
    db_engine_off = get_engine("sqlite:///:memory:")
    init_db(db_engine_off)
    eng_off = PipelineEngine(
        job_id="parity-off",
        source_url=video_path,
        scene_config_path="configs/scenes/scene_01_cctv.json",
        config_path="configs/pipeline.yaml",
        db_engine=db_engine_off,
        detector_fn=lambda frame: np.zeros((0, 6), dtype=np.float32),
        enable_telemetry=False,
    )
    eng_off.start()
    time.sleep(0.4)
    eng_off.stop()
    frame_off = eng_off.get_latest_frame()

    # 2. Run with telemetry ON
    db_engine_on = get_engine("sqlite:///:memory:")
    init_db(db_engine_on)
    trace_path = tmp_path / "engine_parity_traces.jsonl"
    eng_on = PipelineEngine(
        job_id="parity-on",
        source_url=video_path,
        scene_config_path="configs/scenes/scene_01_cctv.json",
        config_path="configs/pipeline.yaml",
        db_engine=db_engine_on,
        detector_fn=lambda frame: np.zeros((0, 6), dtype=np.float32),
        enable_telemetry=True,
        trace_path_override=trace_path,
    )
    eng_on.start()
    time.sleep(0.4)
    eng_on.stop()
    frame_on = eng_on.get_latest_frame()

    # Pixel Parity Check
    assert frame_off is not None and frame_on is not None
    assert np.array_equal(frame_off, frame_on), "Frame parity violation with telemetry!"

    # Database event parity
    with Session(db_engine_off) as s_off:
        ev_off = len(s_off.exec(select(CrossingEvent)).all())
    with Session(db_engine_on) as s_on:
        ev_on = len(s_on.exec(select(CrossingEvent)).all())
    assert ev_off == ev_on

    # Telemetry log existence and contents
    assert trace_path.exists()
    traces = eng_on.get_recent_telemetry()
    assert len(traces) >= 3
    assert traces[-1]["fps"] > 0


def test_api_telemetry_recent_endpoint(tmp_path: Path) -> None:
    """Verify FastAPI /v1/telemetry/recent endpoint with active engine and file fallback."""
    fake_traces = [
        {
            "job_id": "job-api-1",
            "frame_idx": 1,
            "timestamp": 100.0,
            "fps": 30.0,
            "stage_durations": {"total_ms": 33.3},
            "reader_queue_depth": 0,
            "alpr_queue_depth": 0,
            "queue_depth": 0,
            "active_tracks": 1,
            "dropped_frames": 0,
        }
    ]

    mock_engine = MagicMock(spec=PipelineEngine)
    mock_engine.job_id = "job-api-1"
    mock_engine.is_running = True
    mock_engine.get_recent_telemetry.return_value = fake_traces

    def mock_factory(**kwargs) -> PipelineEngine:
        return mock_engine

    app = create_app(
        db_url="sqlite:///:memory:",
        pipeline_config_path="configs/pipeline.yaml",
        engine_factory=mock_factory,
    )
    client = TestClient(app)

    res = client.get("/v1/telemetry/recent")
    assert res.status_code == 200
    assert isinstance(res.json(), list)

    res_start = client.post(
        "/v1/jobs",
        json={
            "source_url": "dummy.mp4",
            "scene_id": "scene_01_cctv",
        },
    )
    assert res_start.status_code == 201
    created_job_id = res_start.json()["id"]

    res_tel = client.get(f"/v1/telemetry/recent?job_id={created_job_id}")
    assert res_tel.status_code == 200
    data = res_tel.json()
    assert len(data) == 1
    assert data[0]["job_id"] == "job-api-1"
    assert data[0]["fps"] == 30.0

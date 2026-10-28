"""Unit tests for FastAPI REST endpoints and MJPEG live stream (Issue #68 / W12-5)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from src.pipeline.engine import PipelineEngine
from src.serving.app import create_app


def mock_engine_factory(**kwargs) -> PipelineEngine:
    """Create a mock PipelineEngine that does not spawn real background threads."""
    mock = MagicMock(spec=PipelineEngine)
    mock.job_id = kwargs.get("job_id", "test-job")
    mock.is_running = True
    mock.processed_frames = 10

    # Synthetic frame (100x100 BGR)
    dummy_frame = np.full((100, 100, 3), 128, dtype=np.uint8)
    mock.get_latest_frame.return_value = dummy_frame

    def mock_stop(timeout=5.0):
        mock.is_running = False

    mock.stop.side_effect = mock_stop
    return mock


def test_api_health_and_readiness() -> None:
    """Test /health and /health/ready endpoints."""
    app = create_app(
        db_url="sqlite:///:memory:",
        pipeline_config_path="configs/pipeline.yaml",
        engine_factory=mock_engine_factory,
    )
    client = TestClient(app)

    res_h = client.get("/health")
    assert res_h.status_code == 200
    assert res_h.json() == {"status": "ok"}

    res_r = client.get("/health/ready")
    assert res_r.status_code == 200
    data = res_r.json()
    assert data["status"] == "ready"
    assert data["database"] == "connected"


def test_api_job_lifecycle_and_concurrency_guard() -> None:
    """Test job submission, concurrency 409 conflict, retrieval, and cancellation."""
    app = create_app(
        db_url="sqlite:///:memory:",
        pipeline_config_path="configs/pipeline.yaml",
        scenes_dir="configs/scenes",
        engine_factory=mock_engine_factory,
    )
    client = TestClient(app)

    # 1. Invalid scene ID -> 404
    res_bad = client.post(
        "/v1/jobs",
        json={"source_url": "sample.mp4", "scene_id": "non_existent_scene"},
    )
    assert res_bad.status_code == 404

    # 2. Valid job creation -> 201
    res1 = client.post(
        "/v1/jobs",
        json={"source_url": "sample.mp4", "scene_id": "scene_01_cctv"},
    )
    assert res1.status_code == 201
    job1 = res1.json()
    job1_id = job1["id"]
    assert job1["status"] in ("pending", "running")

    # 3. Concurrency guard: launch second job while first is running -> 409 Conflict
    res2 = client.post(
        "/v1/jobs",
        json={"source_url": "sample2.mp4", "scene_id": "scene_01_cctv"},
    )
    assert res2.status_code == 409
    assert "Another job is currently running" in res2.json()["detail"]

    # 4. Fetch job by ID
    res_get = client.get(f"/v1/jobs/{job1_id}")
    assert res_get.status_code == 200
    assert res_get.json()["id"] == job1_id

    # 5. Fetch non-existent job -> 404
    res_not_found = client.get("/v1/jobs/fake-id-999")
    assert res_not_found.status_code == 404

    # 6. Stop job
    res_del = client.delete(f"/v1/jobs/{job1_id}")
    assert res_del.status_code == 200
    assert res_del.json()["status"] == "completed"

    # 7. Now another job can be started
    res3 = client.post(
        "/v1/jobs",
        json={"source_url": "sample3.mp4", "scene_id": "scene_02_gate"},
    )
    assert res3.status_code == 201


def test_api_events_and_plates_query() -> None:
    """Test /v1/events and /v1/plates endpoints."""
    app = create_app(
        db_url="sqlite:///:memory:",
        pipeline_config_path="configs/pipeline.yaml",
        engine_factory=mock_engine_factory,
    )
    client = TestClient(app)

    res_ev = client.get("/v1/events")
    assert res_ev.status_code == 200
    assert isinstance(res_ev.json(), list)

    res_pl = client.get("/v1/plates")
    assert res_pl.status_code == 200
    assert isinstance(res_pl.json(), list)


def test_api_mjpeg_stream() -> None:
    """Test /v1/stream/{job_id} live multipart output."""
    app = create_app(
        db_url="sqlite:///:memory:",
        pipeline_config_path="configs/pipeline.yaml",
        scenes_dir="configs/scenes",
        engine_factory=mock_engine_factory,
    )
    client = TestClient(app)

    # Start job
    res_job = client.post(
        "/v1/jobs",
        json={"source_url": "sample.mp4", "scene_id": "scene_01_cctv"},
    )
    job_id = res_job.json()["id"]

    # Stream max 2 frames
    res_stream = client.get(f"/v1/stream/{job_id}?max_frames=2")
    assert res_stream.status_code == 200
    assert "multipart/x-mixed-replace" in res_stream.headers["content-type"]
    assert b"--frame" in res_stream.content
    assert b"\xff\xd8" in res_stream.content  # JPEG SOI header

    # Stop job and verify stream returns 400
    client.delete(f"/v1/jobs/{job_id}")
    res_stopped = client.get(f"/v1/stream/{job_id}")
    assert res_stopped.status_code == 400


def test_api_stream_non_existent_returns_404() -> None:
    """Test streaming for non-existent job ID returns 404."""
    app = create_app(
        db_url="sqlite:///:memory:",
        pipeline_config_path="configs/pipeline.yaml",
        engine_factory=mock_engine_factory,
    )
    client = TestClient(app)
    res = client.get("/v1/stream/missing-job-xyz")
    assert res.status_code == 404


def test_api_delete_non_existent_job_returns_404() -> None:
    """Test deleting non-existent job ID returns 404."""
    app = create_app(
        db_url="sqlite:///:memory:",
        pipeline_config_path="configs/pipeline.yaml",
        engine_factory=mock_engine_factory,
    )
    client = TestClient(app)
    res = client.delete("/v1/jobs/missing-job-xyz")
    assert res.status_code == 404


def test_api_ready_missing_config_returns_503() -> None:
    """Test readiness check returns 503 when pipeline config file is missing."""
    app = create_app(
        db_url="sqlite:///:memory:",
        pipeline_config_path="configs/non_existent_file.yaml",
        engine_factory=mock_engine_factory,
    )
    client = TestClient(app)
    res = client.get("/health/ready")
    assert res.status_code == 503
    assert "missing" in res.json()["detail"].lower()


def test_api_delete_persists_processed_frames() -> None:
    """Test that DELETE /v1/jobs/{job_id} writes engine.processed_frames to database."""
    app = create_app(
        db_url="sqlite:///:memory:",
        pipeline_config_path="configs/pipeline.yaml",
        scenes_dir="configs/scenes",
        engine_factory=mock_engine_factory,
    )
    client = TestClient(app)

    res_post = client.post(
        "/v1/jobs",
        json={"source_url": "test.mp4", "scene_id": "scene_01_cctv"},
    )
    job_id = res_post.json()["id"]

    res_del = client.delete(f"/v1/jobs/{job_id}")
    assert res_del.status_code == 200
    assert res_del.json()["status"] == "completed"
    assert res_del.json()["processed_frames"] == 10

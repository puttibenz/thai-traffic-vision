"""Unit tests for FastAPI REST endpoints and MJPEG live stream (Issue #68 / W12-5)."""

from __future__ import annotations

from pathlib import Path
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
    assert data["active_job_id"] is None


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


def test_api_fetch_plate_crop(tmp_path: Path) -> None:
    """Test GET /v1/plates/{plate_id}/crop endpoint."""
    from sqlmodel import Session

    from src.serving.db import get_engine, init_db, upsert_plate_read

    db_path = tmp_path / "test_crop.db"
    db_engine = get_engine(f"sqlite:///{db_path}")
    init_db(db_engine)

    # Create dummy crop image file
    crop_dir = tmp_path / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    crop_file = crop_dir / "1.jpg"
    dummy_jpeg_bytes = (
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xdb"
    )
    crop_file.write_bytes(dummy_jpeg_bytes)

    with Session(db_engine) as session:
        # Record with existing crop file
        p1 = upsert_plate_read(
            session=session,
            job_id="job-crop-1",
            track_id=1,
            plate_text="1กข1234",
            display_text="1กข 1234",
            province="กรุงเทพมหานคร",
            confidence=0.95,
            is_valid_format=True,
            needs_review=False,
            num_frames=5,
            timestamp=1.0,
            crop_path=str(crop_file),
        )
        p1_id = p1.id

        # Record without crop file
        p2 = upsert_plate_read(
            session=session,
            job_id="job-crop-1",
            track_id=2,
            plate_text="2กข5678",
            display_text="2กข 5678",
            province="กรุงเทพมหานคร",
            confidence=0.80,
            is_valid_format=True,
            needs_review=True,
            num_frames=3,
            timestamp=2.0,
            crop_path=None,
        )
        p2_id = p2.id

    app = create_app(
        db_url=f"sqlite:///{db_path}",
        pipeline_config_path="configs/pipeline.yaml",
        engine_factory=mock_engine_factory,
    )
    client = TestClient(app)

    # 1. Success case: fetch existing crop
    res1 = client.get(f"/v1/plates/{p1_id}/crop")
    assert res1.status_code == 200
    assert res1.headers["content-type"] == "image/jpeg"
    assert res1.content == dummy_jpeg_bytes

    # 2. 404 case: plate record exists but crop_path is None
    res2 = client.get(f"/v1/plates/{p2_id}/crop")
    assert res2.status_code == 404
    assert "no crop path" in res2.json()["detail"].lower()

    # 3. 404 case: non-existent plate record
    res3 = client.get("/v1/plates/99999/crop")
    assert res3.status_code == 404
    assert "not found" in res3.json()["detail"].lower()


def test_api_readiness_returns_active_job_id() -> None:
    """Test readiness check returns active_job_id during job lifecycle."""
    app = create_app(
        db_url="sqlite:///:memory:",
        pipeline_config_path="configs/pipeline.yaml",
        scenes_dir="configs/scenes",
        engine_factory=mock_engine_factory,
    )
    client = TestClient(app)

    # 1. Initially no active job
    res0 = client.get("/health/ready")
    assert res0.status_code == 200
    assert res0.json()["active_job_id"] is None
    assert res0.json()["active_jobs"] == 0

    # 2. Start a job
    res_post = client.post(
        "/v1/jobs",
        json={"source_url": "sample.mp4", "scene_id": "scene_01_cctv"},
    )
    assert res_post.status_code == 201
    job_id = res_post.json()["id"]

    # 3. Check readiness reports active_job_id
    res_r = client.get("/health/ready")
    assert res_r.status_code == 200
    assert res_r.json()["active_job_id"] == job_id
    assert res_r.json()["active_jobs"] == 1

    # 4. Stop job and check readiness active_job_id returns to None
    res_del = client.delete(f"/v1/jobs/{job_id}")
    assert res_del.status_code == 200

    res_r2 = client.get("/health/ready")
    assert res_r2.status_code == 200
    assert res_r2.json()["active_job_id"] is None
    assert res_r2.json()["active_jobs"] == 0

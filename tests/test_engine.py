"""Unit tests for PipelineEngine orchestration and async ALPR worker (Issue #67 / W12-4)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlmodel import Session, select

from src.pipeline.engine import PipelineEngine
from src.serving.db import get_engine, init_db
from src.serving.schemas import CrossingEvent, Job, PlateRead


def create_test_video(path: Path, num_frames: int = 15, w: int = 1920, h: int = 1080) -> Path:
    """Create a deterministic MP4 test video."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    for _ in range(num_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_pipeline_engine_missing_configs() -> None:
    """Test that missing configuration files raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Pipeline config"):
        PipelineEngine(
            job_id="test-1",
            source_url="dummy.mp4",
            scene_config_path="configs/scenes/scene_01_cctv.json",
            config_path="non_existent_config.yaml",
        )

    with pytest.raises(FileNotFoundError, match="Scene config"):
        PipelineEngine(
            job_id="test-1",
            source_url="dummy.mp4",
            scene_config_path="non_existent_scene.json",
            config_path="configs/pipeline.yaml",
        )


def test_pipeline_engine_zero_detections(tmp_path: Path) -> None:
    """Test pipeline execution when no vehicles are detected."""
    video_path = create_test_video(tmp_path / "test_zero.mp4", num_frames=5)
    db_engine = get_engine("sqlite:///:memory:")
    init_db(db_engine)

    with Session(db_engine) as session:
        job = Job(id="job-zero", source_url=str(video_path), scene_id="scene_01_cctv")
        session.add(job)
        session.commit()

    engine = PipelineEngine(
        job_id="job-zero",
        source_url=video_path,
        scene_config_path="configs/scenes/scene_01_cctv.json",
        config_path="configs/pipeline.yaml",
        db_engine=db_engine,
        detector_fn=lambda frame: np.zeros((0, 6), dtype=np.float32),
    )
    engine.start()
    time.sleep(0.5)
    engine.stop()

    assert engine.is_running is False
    assert engine.processed_frames >= 3


def test_pipeline_engine_deterministic_flow(tmp_path: Path) -> None:
    """Test full perception loop with mock detector and mock ALPR."""
    video_path = create_test_video(tmp_path / "test_flow.mp4", num_frames=12)
    db_path = tmp_path / "test_flow.db"
    db_engine = get_engine(f"sqlite:///{db_path}")
    init_db(db_engine)

    # Pre-populate Job row
    with Session(db_engine) as session:
        job = Job(
            id="job-flow-1",
            source_url=str(video_path),
            scene_id="scene_01_cctv",
            scene_profile="overview_cctv",
        )
        session.add(job)
        session.commit()

    call_count = [0]

    def mock_detector(frame: np.ndarray) -> np.ndarray:
        call_count[0] += 1
        idx = call_count[0]
        # Move bottom-center anchor across y=750: y1=550+idx*20, y2=700+idx*20 (height=150)
        y1 = 550.0 + idx * 20.0
        y2 = 700.0 + idx * 20.0
        return np.array([[400.0, y1, 550.0, y2, 0.95, 0.0]], dtype=np.float32)

    def mock_alpr(crop: np.ndarray, track_id: int):
        plate_box = [20.0, 30.0, 100.0, 60.0]
        return (plate_box, "3กธ5415", 0.95, 120.0, "กรุงเทพมหานคร", 1.0)

    engine = PipelineEngine(
        job_id="job-flow-1",
        source_url=video_path,
        scene_config_path="configs/scenes/scene_01_cctv.json",
        config_path="configs/pipeline.yaml",
        db_engine=db_engine,
        privacy_mode=True,
        detector_fn=mock_detector,
        alpr_fn=mock_alpr,
    )

    engine.start()
    time.sleep(1.0)

    # Verify latest frame is available and has annotations
    frame = engine.get_latest_frame()
    assert frame is not None
    assert frame.shape == (1080, 1920, 3)

    engine.stop()
    assert engine.is_running is False
    assert engine.processed_frames >= 10

    # Verify events and plate in database
    with Session(db_engine) as session:
        crossings = session.exec(select(CrossingEvent)).all()
        plates = session.exec(select(PlateRead)).all()

        assert len(crossings) >= 1
        assert crossings[0].line_id == "line_main"

        assert len(plates) >= 1
        assert plates[0].plate_text == "3กธ5415"
        assert plates[0].province == "กรุงเทพมหานคร"
        assert plates[0].is_valid_format is True
        assert plates[0].crop_path is not None
        assert Path(plates[0].crop_path).exists()


def test_pipeline_engine_early_stop(tmp_path: Path) -> None:
    """Test stopping the engine immediately after starting."""
    video_path = create_test_video(tmp_path / "test_early.mp4", num_frames=30)
    engine = PipelineEngine(
        job_id="job-early",
        source_url=video_path,
        scene_config_path="configs/scenes/scene_01_cctv.json",
        config_path="configs/pipeline.yaml",
    )
    engine.start()
    assert engine.is_running is True
    engine.stop()
    assert engine.is_running is False


def test_pipeline_engine_gate_alpr_profile(tmp_path: Path) -> None:
    """Test pipeline initialization with gate_alpr profile."""
    video_path = create_test_video(tmp_path / "test_gate.mp4", num_frames=5)
    engine = PipelineEngine(
        job_id="job-gate",
        source_url=video_path,
        scene_config_path="configs/scenes/scene_02_gate.json",
        config_path="configs/pipeline.yaml",
    )
    assert engine.scene_profile == "gate_alpr"
    assert engine.fps == 50.0


def test_pipeline_engine_real_models_smoke(tmp_path: Path) -> None:
    """Smoke test PipelineEngine initialization and inference with real weights without mocks."""
    video_path = create_test_video(tmp_path / "test_smoke.mp4", num_frames=5)
    db_engine = get_engine("sqlite:///:memory:")
    init_db(db_engine)

    with Session(db_engine) as session:
        job = Job(id="job-smoke", source_url=str(video_path), scene_id="scene_01_cctv")
        session.add(job)
        session.commit()

    engine = PipelineEngine(
        job_id="job-smoke",
        source_url=video_path,
        scene_config_path="configs/scenes/scene_01_cctv.json",
        config_path="configs/pipeline.yaml",
        db_engine=db_engine,
        # NO detector_fn or alpr_fn passed -> exercises real models or clean fallback
    )

    # Verify detector execution returns valid ndarray shape (N, 6)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dets = engine._run_detector(dummy_frame)
    assert isinstance(dets, np.ndarray)
    assert dets.ndim == 2
    assert dets.shape[1] == 6

    # Test running real perception loop for a few frames
    engine.start()
    time.sleep(0.5)
    engine.stop()

    assert engine.is_running is False
    assert engine.processed_frames >= 1


def test_pipeline_engine_invalid_backend_raises(tmp_path: Path) -> None:
    """Verify ValueError when unsupported backend is requested."""
    video_path = create_test_video(tmp_path / "test_err.mp4", num_frames=2)
    with pytest.raises(ValueError, match="Unsupported backend"):
        PipelineEngine(
            job_id="job-err",
            source_url=video_path,
            scene_config_path="configs/scenes/scene_01_cctv.json",
            config_path="configs/pipeline.yaml",
            backend_override="invalid_backend",
        )


def test_pipeline_engine_backend_overrides(tmp_path: Path) -> None:
    """Verify backend and device overrides."""
    video_path = create_test_video(tmp_path / "test_overrides.mp4", num_frames=2)
    engine = PipelineEngine(
        job_id="job-override",
        source_url=video_path,
        scene_config_path="configs/scenes/scene_01_cctv.json",
        config_path="configs/pipeline.yaml",
        backend_override="onnx_fp32",
        device_override="cpu",
    )
    assert engine.backend == "onnx_fp32"
    assert engine.device == "cpu"


def test_pipeline_engine_default_config_contract(tmp_path: Path) -> None:
    """Verify that default pipeline config contracts are satisfied for YOLO11s v4."""
    import yaml

    raw_cfg = yaml.safe_load(Path("configs/pipeline.yaml").read_text(encoding="utf-8"))
    expected_det_path = str(raw_cfg.get("detector", {}).get("model_path"))

    video_path = create_test_video(tmp_path / "test_contract.mp4", num_frames=2)
    engine = PipelineEngine(
        job_id="job-contract",
        source_url=video_path,
        scene_config_path="configs/scenes/scene_01_cctv.json",
        config_path="configs/pipeline.yaml",
        backend_override="pytorch_fp32",
        device_override="cpu",
    )
    assert engine.det_imgsz == 800
    assert engine.det_model_path == expected_det_path
    assert engine.ocr_backend == "hybrid"

"""FastAPI REST endpoints and MJPEG video streaming server (Issue #68 / W12-5)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.engine import Engine
from sqlmodel import Session, text

from src.pipeline.engine import PipelineEngine
from src.pipeline.telemetry import read_recent_traces_from_file
from src.serving.db import (
    create_job,
    get_active_running_job,
    get_engine,
    get_job,
    init_db,
    query_events,
    query_plates,
    update_job_status,
)
from src.serving.schemas import (
    Job,
    JobCreateRequest,
    PlateRead,
    UnifiedEventResponse,
)
from src.serving.stream import mjpeg_stream_generator


def create_app(
    db_url: str = "sqlite:///data/traffic_events.db",
    pipeline_config_path: str | Path = "configs/pipeline.yaml",
    scenes_dir: str | Path = "configs/scenes",
    engine_factory: Callable[..., PipelineEngine] | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application.

    Args:
        db_url: Database connection string.
        pipeline_config_path: Path to pipeline YAML configuration.
        scenes_dir: Path to directory containing scene JSON files.
        engine_factory: Optional factory callable for creating PipelineEngine.

    Returns:
        Configured FastAPI application instance.
    """
    app = FastAPI(
        title="ThaiTraffic Vision API",
        version="0.1.0",
        description="Real-time Thai Traffic Vision & ALPR Analytics API",
    )

    db_engine: Engine = get_engine(db_url)
    init_db(db_engine)

    def get_db_session() -> Any:
        with Session(db_engine) as session:
            yield session

    active_engines: dict[str, PipelineEngine] = {}

    default_trace_path = "runs/traces.jsonl"
    cfg_p = Path(pipeline_config_path)
    if cfg_p.exists():
        try:
            with open(cfg_p, encoding="utf-8") as f:
                c = yaml.safe_load(f) or {}
                default_trace_path = c.get("telemetry", {}).get(
                    "trace_path", "runs/traces.jsonl"
                )
        except Exception:
            pass

    def default_engine_factory(**kwargs: Any) -> PipelineEngine:
        return PipelineEngine(**kwargs)

    factory = engine_factory if engine_factory is not None else default_engine_factory

    @app.get("/health", status_code=status.HTTP_200_OK)
    def health_check() -> dict[str, str]:
        """Liveness health check endpoint."""
        return {"status": "ok"}

    @app.get("/health/ready", status_code=status.HTTP_200_OK)
    def readiness_check(session: Session = Depends(get_db_session)) -> dict[str, Any]:
        """Readiness check validating database and configuration availability."""
        try:
            session.exec(text("SELECT 1"))  # type: ignore[call-overload]
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Database connection failed: {e}",
            ) from e

        cfg_p = Path(pipeline_config_path)
        if not cfg_p.exists():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Pipeline configuration missing: {pipeline_config_path}",
            )

        running_ids = [jid for jid, e in active_engines.items() if e.is_running]
        active_job_id: str | None = running_ids[0] if running_ids else None
        if active_job_id is None:
            active_db = get_active_running_job(session)
            if active_db is not None:
                active_job_id = active_db.id

        return {
            "status": "ready",
            "database": "connected",
            "active_jobs": len(running_ids),
            "active_job_id": active_job_id,
        }

    @app.post(
        "/v1/jobs",
        response_model=Job,
        status_code=status.HTTP_201_CREATED,
    )
    def start_job(
        req: JobCreateRequest, session: Session = Depends(get_db_session)
    ) -> Job:
        """Create and launch a new video analytics processing job."""
        # 1. Concurrency guard: Only 1 active running job permitted to protect GPU VRAM
        active_db_job = get_active_running_job(session)
        running_in_mem = any(e.is_running for e in active_engines.values())
        if active_db_job is not None or running_in_mem:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Another job is currently running",
            )

        # 2. Scene configuration validation
        scene_file = Path(scenes_dir) / f"{req.scene_id}.json"
        if not scene_file.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Scene config not found: {req.scene_id}",
            )

        with open(scene_file, encoding="utf-8") as f:
            scene_info = json.load(f)
        profile = scene_info.get("scene_profile", "overview_cctv")

        # 3. Create database job record
        job = create_job(
            session=session,
            source_url=req.source_url,
            scene_id=req.scene_id,
            scene_profile=profile,
            privacy_mode=req.privacy_mode,
        )

        # 4. Instantiate and launch engine
        try:
            eng = factory(
                job_id=job.id,
                source_url=req.source_url,
                scene_config_path=scene_file,
                config_path=pipeline_config_path,
                db_engine=db_engine,
                privacy_mode=req.privacy_mode,
            )
            eng.start()
            active_engines[job.id] = eng
        except Exception as e:
            update_job_status(session, job.id, "failed", error_message=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to launch pipeline engine: {e}",
            ) from e

        return job

    @app.get("/v1/jobs/{job_id}", response_model=Job)
    def fetch_job(job_id: str, session: Session = Depends(get_db_session)) -> Job:
        """Retrieve job record by ID."""
        job = get_job(session, job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Job not found",
            )
        return job

    @app.delete("/v1/jobs/{job_id}", response_model=Job)
    def stop_job(job_id: str, session: Session = Depends(get_db_session)) -> Job:
        """Stop an active job and finalize its status."""
        job = get_job(session, job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Job not found",
            )

        frames_done: int | None = None
        if job_id in active_engines:
            eng = active_engines.pop(job_id)
            eng.stop()
            frames_done = eng.processed_frames

        updated = update_job_status(
            session, job_id, "completed", processed_frames=frames_done
        )
        return updated or job

    @app.get("/v1/events", response_model=list[UnifiedEventResponse])
    def fetch_events(
        job_id: str | None = None,
        event_type: Literal["crossing", "stop"] | None = None,
        class_name: str | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        limit: int = 100,
        session: Session = Depends(get_db_session),
    ) -> list[UnifiedEventResponse]:
        """Query traffic events filtered by criteria, sorted by timestamp descending."""
        return query_events(
            session=session,
            job_id=job_id,
            event_type=event_type,
            class_name=class_name,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
        )

    @app.get("/v1/plates", response_model=list[PlateRead])
    def fetch_plates(
        q: str | None = None,
        province: str | None = None,
        track_id: int | None = None,
        job_id: str | None = None,
        needs_review: bool | None = None,
        limit: int = 100,
        session: Session = Depends(get_db_session),
    ) -> list[PlateRead]:
        """Search consolidated license plate recognition results."""
        return query_plates(
            session=session,
            q=q,
            province=province,
            track_id=track_id,
            job_id=job_id,
            needs_review=needs_review,
            limit=limit,
        )

    @app.get("/v1/plates/{plate_id}/crop")
    def fetch_plate_crop(
        plate_id: int, session: Session = Depends(get_db_session)
    ) -> FileResponse:
        """Fetch cropped license plate image for a specific plate read record."""
        plate = session.get(PlateRead, plate_id)
        if plate is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Plate read record not found: {plate_id}",
            )

        if not plate.crop_path:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No crop path recorded for plate read: {plate_id}",
            )

        p = Path(plate.crop_path)
        if not p.exists() or not p.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Plate crop file not found on disk: {plate.crop_path}",
            )

        return FileResponse(str(p), media_type="image/jpeg")

    @app.get("/v1/stream/{job_id}")
    def live_stream(
        job_id: str,
        max_frames: int | None = None,
        session: Session = Depends(get_db_session),
    ) -> StreamingResponse:
        """Stream real-time MJPEG video multipart feed from active engine."""
        job = get_job(session, job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Job not found",
            )

        if job_id not in active_engines:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Job is not actively streaming",
            )

        eng = active_engines[job_id]
        return StreamingResponse(
            mjpeg_stream_generator(eng, max_frames=max_frames),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/v1/telemetry/recent")
    def get_recent_telemetry_endpoint(
        job_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve recent telemetry trace records from active engine or trace log file."""
        bounded_limit = max(1, min(int(limit), 300))
        if job_id is not None and job_id in active_engines:
            eng = active_engines[job_id]
            if hasattr(eng, "get_recent_telemetry"):
                records = eng.get_recent_telemetry(limit=bounded_limit)
                if isinstance(records, list) and len(records) > 0:
                    return records

        if job_id is None and active_engines:
            for eng in active_engines.values():
                if getattr(eng, "is_running", False) and hasattr(eng, "get_recent_telemetry"):
                    records = eng.get_recent_telemetry(limit=bounded_limit)
                    if isinstance(records, list) and len(records) > 0:
                        return records

        return read_recent_traces_from_file(
            default_trace_path, limit=bounded_limit, job_id=job_id
        )

    return app


app: FastAPI = create_app()

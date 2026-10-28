"""Database engine and CRUD helpers for traffic serving (Issue #65 / W12-2)."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Literal

from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from src.serving.schemas import (
    CrossingEvent,
    Job,
    PlateRead,
    StopEvent,
    UnifiedEventResponse,
    utc_now,
)


def get_engine(db_url: str = "sqlite:///data/traffic_events.db") -> Engine:
    """Create and configure SQLAlchemy engine.

    Args:
        db_url: Database connection string.

    Returns:
        Engine instance configured for concurrent thread access.
    """
    if db_url == "sqlite:///:memory:":
        return create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )

    if db_url.startswith("sqlite:///"):
        path_str = db_url.replace("sqlite:///", "")
        db_path = Path(path_str)
        if db_path.parent:
            db_path.parent.mkdir(parents=True, exist_ok=True)

    return create_engine(
        db_url,
        connect_args={"check_same_thread": False},
    )


def init_db(engine: Engine) -> None:
    """Initialize database tables if they do not exist."""
    SQLModel.metadata.create_all(engine)


def get_session(engine: Engine) -> Generator[Session, None, None]:
    """Yield a database session and ensure clean closure."""
    with Session(engine) as session:
        yield session


def create_job(
    session: Session,
    source_url: str,
    scene_id: str,
    scene_profile: str = "overview_cctv",
    privacy_mode: bool = True,
) -> Job:
    """Create a new processing job record in pending status."""
    job = Job(
        source_url=source_url,
        scene_id=scene_id,
        scene_profile=scene_profile,
        privacy_mode=privacy_mode,
        status="pending",
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def get_job(session: Session, job_id: str) -> Job | None:
    """Fetch job record by ID."""
    return session.get(Job, job_id)


def get_active_running_job(session: Session) -> Job | None:
    """Return currently running or pending job if one exists."""
    stmt = select(Job).where(Job.status.in_(["pending", "running"])).limit(1)
    return session.exec(stmt).first()


def update_job_status(
    session: Session,
    job_id: str,
    status: Literal["pending", "running", "completed", "failed"],
    processed_frames: int | None = None,
    error_message: str | None = None,
) -> Job | None:
    """Update lifecycle status and progress metrics of a job."""
    job = session.get(Job, job_id)
    if job is None:
        return None

    job.status = status
    if processed_frames is not None:
        job.processed_frames = processed_frames
    if error_message is not None:
        job.error_message = error_message
    job.updated_at = utc_now()

    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def add_crossing_event(session: Session, event: CrossingEvent) -> CrossingEvent:
    """Insert a new line crossing event."""
    session.add(event)
    session.commit()
    session.refresh(event)
    return event


def add_stop_event(session: Session, event: StopEvent) -> StopEvent:
    """Insert a new zone stop / prolonged dwell event."""
    session.add(event)
    session.commit()
    session.refresh(event)
    return event


def upsert_plate_read(
    session: Session,
    job_id: str,
    track_id: int,
    plate_text: str,
    display_text: str,
    province: str,
    confidence: float,
    is_valid_format: bool,
    needs_review: bool,
    num_frames: int,
    timestamp: float,
    crop_path: str | None = None,
) -> PlateRead:
    """Insert or update consolidated license plate reading for a vehicle track."""
    stmt = (
        select(PlateRead)
        .where(PlateRead.job_id == job_id, PlateRead.track_id == track_id)
        .limit(1)
    )
    existing = session.exec(stmt).first()

    if existing is not None:
        existing.plate_text = plate_text
        existing.display_text = display_text
        existing.province = province
        existing.confidence = confidence
        existing.is_valid_format = is_valid_format
        existing.needs_review = needs_review
        existing.num_frames = num_frames
        existing.timestamp = timestamp
        if crop_path is not None:
            existing.crop_path = crop_path
        existing.updated_at = utc_now()
        session.add(existing)
        session.commit()
        session.refresh(existing)
        return existing

    record = PlateRead(
        job_id=job_id,
        track_id=track_id,
        plate_text=plate_text,
        display_text=display_text,
        province=province,
        confidence=confidence,
        is_valid_format=is_valid_format,
        needs_review=needs_review,
        num_frames=num_frames,
        crop_path=crop_path,
        timestamp=timestamp,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def query_events(
    session: Session,
    job_id: str | None = None,
    event_type: Literal["crossing", "stop"] | None = None,
    class_name: str | None = None,
    start_time: float | None = None,
    end_time: float | None = None,
    limit: int = 100,
) -> list[UnifiedEventResponse]:
    """Query traffic events and return a unified list sorted by timestamp descending."""
    results: list[UnifiedEventResponse] = []

    if event_type in (None, "crossing"):
        stmt_cross = select(CrossingEvent)
        if job_id is not None:
            stmt_cross = stmt_cross.where(CrossingEvent.job_id == job_id)
        if class_name is not None:
            stmt_cross = stmt_cross.where(CrossingEvent.class_name == class_name)
        if start_time is not None:
            stmt_cross = stmt_cross.where(CrossingEvent.timestamp >= start_time)
        if end_time is not None:
            stmt_cross = stmt_cross.where(CrossingEvent.timestamp <= end_time)

        for c in session.exec(stmt_cross).all():
            results.append(
                UnifiedEventResponse(
                    id=c.id or 0,
                    event_type="crossing",
                    job_id=c.job_id,
                    track_id=c.track_id,
                    class_name=c.class_name,
                    line_id=c.line_id,
                    direction=c.direction,
                    speed_kmh=c.speed_kmh,
                    frame_idx=c.frame_idx,
                    timestamp=c.timestamp,
                    created_at=c.created_at,
                )
            )

    if event_type in (None, "stop"):
        stmt_stop = select(StopEvent)
        if job_id is not None:
            stmt_stop = stmt_stop.where(StopEvent.job_id == job_id)
        if class_name is not None:
            stmt_stop = stmt_stop.where(StopEvent.class_name == class_name)
        if start_time is not None:
            stmt_stop = stmt_stop.where(StopEvent.timestamp >= start_time)
        if end_time is not None:
            stmt_stop = stmt_stop.where(StopEvent.timestamp <= end_time)

        for s in session.exec(stmt_stop).all():
            results.append(
                UnifiedEventResponse(
                    id=s.id or 0,
                    event_type="stop",
                    job_id=s.job_id,
                    track_id=s.track_id,
                    class_name=s.class_name,
                    zone_id=s.zone_id,
                    dwell_duration_sec=s.dwell_duration_sec,
                    speed_kmh=s.speed_val,
                    frame_idx=s.frame_idx,
                    timestamp=s.timestamp,
                    created_at=s.created_at,
                )
            )

    results.sort(key=lambda ev: (ev.timestamp, ev.id), reverse=True)
    return results[:limit]


def query_plates(
    session: Session,
    q: str | None = None,
    province: str | None = None,
    track_id: int | None = None,
    job_id: str | None = None,
    needs_review: bool | None = None,
    limit: int = 100,
) -> list[PlateRead]:
    """Query license plate recognition records."""
    stmt = select(PlateRead)

    if job_id is not None:
        stmt = stmt.where(PlateRead.job_id == job_id)
    if track_id is not None:
        stmt = stmt.where(PlateRead.track_id == track_id)
    if province is not None:
        stmt = stmt.where(PlateRead.province == province)
    if needs_review is not None:
        stmt = stmt.where(PlateRead.needs_review == needs_review)

    if q is not None and q.strip():
        q_raw = q.strip()
        q_clean = q_raw.replace(" ", "")
        stmt = stmt.where(
            (PlateRead.plate_text.contains(q_clean))  # type: ignore[attr-defined]
            | (PlateRead.display_text.contains(q_raw))  # type: ignore[attr-defined]
        )

    stmt = stmt.order_by(PlateRead.timestamp.desc(), PlateRead.id.desc()).limit(limit)  # type: ignore[attr-defined]
    return list(session.exec(stmt).all())

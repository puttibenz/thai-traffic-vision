"""SQLModel schemas and Pydantic models for traffic events and jobs (Issue #65 / W12-2)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel
from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    """Return current UTC datetime."""
    return datetime.now(UTC)


class Job(SQLModel, table=True):
    """Job processing lifecycle record."""

    __tablename__ = "jobs"

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    source_url: str = Field(index=True)
    scene_id: str = Field(index=True)
    scene_profile: str = Field(default="overview_cctv")
    privacy_mode: bool = Field(default=True)
    status: str = Field(default="pending", index=True)
    processed_frames: int = Field(default=0)
    error_message: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class CrossingEvent(SQLModel, table=True):
    """Vehicle counting line crossing event database record."""

    __tablename__ = "crossing_events"

    id: int | None = Field(default=None, primary_key=True)
    job_id: str = Field(foreign_key="jobs.id", index=True)
    track_id: int = Field(index=True)
    line_id: str = Field(index=True)
    class_name: str = Field(index=True)
    direction: str = Field(index=True)
    speed_kmh: float | None = Field(default=None)
    frame_idx: int = Field(default=0)
    timestamp: float = Field(index=True)
    created_at: datetime = Field(default_factory=utc_now)


class StopEvent(SQLModel, table=True):
    """Vehicle stationary/dwell zone alert database record."""

    __tablename__ = "stop_events"

    id: int | None = Field(default=None, primary_key=True)
    job_id: str = Field(foreign_key="jobs.id", index=True)
    track_id: int = Field(index=True)
    zone_id: str = Field(index=True)
    class_name: str = Field(index=True)
    dwell_duration_sec: float
    speed_val: float = Field(default=0.0)
    frame_idx: int = Field(default=0)
    timestamp: float = Field(index=True)
    created_at: datetime = Field(default_factory=utc_now)


class PlateRead(SQLModel, table=True):
    """Consolidated license plate recognition result per vehicle track."""

    __tablename__ = "plate_reads"

    id: int | None = Field(default=None, primary_key=True)
    job_id: str = Field(foreign_key="jobs.id", index=True)
    track_id: int = Field(index=True)
    plate_text: str = Field(index=True)
    display_text: str
    province: str = Field(default="", index=True)
    confidence: float
    is_valid_format: bool = Field(default=False)
    needs_review: bool = Field(default=True, index=True)
    num_frames: int = Field(default=1)
    crop_path: str | None = Field(default=None)
    timestamp: float = Field(index=True)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class JobCreateRequest(BaseModel):
    """API payload for initiating a video processing job."""

    source_url: str
    scene_id: str = "scene_01_cctv"
    privacy_mode: bool = True


class UnifiedEventResponse(BaseModel):
    """Normalized response schema combining crossing and stop events."""

    id: int
    event_type: Literal["crossing", "stop"]
    job_id: str
    track_id: int
    class_name: str
    line_id: str | None = None
    direction: str | None = None
    speed_kmh: float | None = None
    zone_id: str | None = None
    dwell_duration_sec: float | None = None
    frame_idx: int
    timestamp: float
    created_at: datetime

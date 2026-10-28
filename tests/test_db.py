"""Unit tests for SQLite database operations and SQLModel schemas (Issue #65 / W12-2)."""

from __future__ import annotations

import numpy as np
from sqlmodel import Session

from src.serving.db import (
    add_crossing_event,
    add_stop_event,
    create_job,
    get_active_running_job,
    get_engine,
    get_job,
    init_db,
    query_events,
    query_plates,
    update_job_status,
    upsert_plate_read,
)
from src.serving.schemas import CrossingEvent, StopEvent


def test_job_crud_lifecycle() -> None:
    """Test job creation, retrieval, active job check, and status updates."""
    engine = get_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        # No active job initially
        assert get_active_running_job(session) is None

        # Create job
        job = create_job(
            session=session,
            source_url="data/raw/scene_01_cctv/video.mp4",
            scene_id="scene_01_cctv",
            scene_profile="overview_cctv",
            privacy_mode=True,
        )
        assert job.id is not None
        assert job.status == "pending"

        # Active job query
        active = get_active_running_job(session)
        assert active is not None
        assert active.id == job.id

        # Update status to running
        updated = update_job_status(session, job.id, "running", processed_frames=50)
        assert updated is not None
        assert updated.status == "running"
        assert updated.processed_frames == 50

        # Retrieve by ID
        fetched = get_job(session, job.id)
        assert fetched is not None
        assert fetched.processed_frames == 50

        # Complete job
        update_job_status(session, job.id, "completed", processed_frames=150)
        assert get_active_running_job(session) is None


def test_events_insert_and_unified_query() -> None:
    """Test adding crossing and stop events and querying them in unified format."""
    engine = get_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        job = create_job(session, "test.mp4", "scene_01_cctv")

        # Add crossing event
        c_ev = CrossingEvent(
            job_id=job.id,
            track_id=10,
            line_id="line_main",
            class_name="car",
            direction="inbound",
            speed_kmh=42.5,
            frame_idx=30,
            timestamp=1.0,
        )
        add_crossing_event(session, c_ev)

        # Add stop event
        s_ev = StopEvent(
            job_id=job.id,
            track_id=12,
            zone_id="zone_crosswalk_box",
            class_name="motorcycle",
            dwell_duration_sec=6.5,
            speed_val=0.5,
            frame_idx=60,
            timestamp=2.0,
        )
        add_stop_event(session, s_ev)

        # Unified query returns both sorted by timestamp desc
        events = query_events(session, job_id=job.id)
        assert len(events) == 2
        assert events[0].event_type == "stop"
        assert events[0].timestamp == 2.0
        assert events[1].event_type == "crossing"
        assert events[1].timestamp == 1.0

        # Query only crossing events
        cross_only = query_events(session, event_type="crossing")
        assert len(cross_only) == 1
        assert cross_only[0].line_id == "line_main"

        # Query only stop events
        stop_only = query_events(session, event_type="stop")
        assert len(stop_only) == 1
        assert stop_only[0].zone_id == "zone_crosswalk_box"


def test_plate_read_upsert_and_query() -> None:
    """Test inserting and updating plate consensus records and substring search."""
    engine = get_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        job = create_job(session, "test.mp4", "scene_02_gate")

        # Initial reading
        r1 = upsert_plate_read(
            session=session,
            job_id=job.id,
            track_id=5,
            plate_text="3กธ5415",
            display_text="3กธ 5415",
            province="กรุงเทพมหานคร",
            confidence=0.75,
            is_valid_format=True,
            needs_review=False,
            num_frames=1,
            timestamp=0.5,
        )
        assert r1.id is not None
        assert r1.num_frames == 1

        # Second observation of same track -> upsert existing row
        r2 = upsert_plate_read(
            session=session,
            job_id=job.id,
            track_id=5,
            plate_text="3กธ5415",
            display_text="3กธ 5415",
            province="กรุงเทพมหานคร",
            confidence=0.88,
            is_valid_format=True,
            needs_review=False,
            num_frames=4,
            timestamp=0.8,
        )
        assert r2.id == r1.id
        assert r2.num_frames == 4
        assert r2.confidence == 0.88

        # Query without space
        res1 = query_plates(session, q="3กธ5415")
        assert len(res1) == 1
        assert res1[0].track_id == 5

        # Query with space
        res2 = query_plates(session, q="3กธ 5415")
        assert len(res2) == 1

        # Query by province
        res_prov = query_plates(session, province="กรุงเทพมหานคร")
        assert len(res_prov) == 1

        # Query needs_review
        res_rev = query_plates(session, needs_review=True)
        assert len(res_rev) == 0


def test_update_job_status_non_existent() -> None:
    """Test update_job_status returns None when job_id does not exist."""
    engine = get_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        res = update_job_status(session, "non_existent_id", "completed")
        assert res is None


def test_query_events_filters_time_and_class() -> None:
    """Test query_events filters by class_name, time window, and limit."""
    engine = get_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        job = create_job(session, "test.mp4", "scene_01_cctv")
        for i in range(5):
            c_ev = CrossingEvent(
                job_id=job.id,
                track_id=i,
                line_id=f"line_{i}",
                class_name="car" if i % 2 == 0 else "bus",
                direction="inbound",
                timestamp=float(i * 10),
            )
            add_crossing_event(session, c_ev)

        # Filter by class_name
        cars = query_events(session, job_id=job.id, class_name="car")
        assert len(cars) == 3

        # Filter by time window
        timed = query_events(session, job_id=job.id, start_time=15.0, end_time=35.0)
        assert len(timed) == 2

        # Filter with limit
        limited = query_events(session, job_id=job.id, limit=2)
        assert len(limited) == 2


def test_upsert_plate_read_repeated_updates_single_row() -> None:
    """Test that repeated upserts for same (job_id, track_id) update the existing row."""
    engine = get_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        job = create_job(session, "test.mp4", "scene_02_gate")
        for i in range(1, 6):
            rec = upsert_plate_read(
                session=session,
                job_id=job.id,
                track_id=99,
                plate_text="1กก1111",
                display_text="1กก 1111",
                province="เชียงใหม่",
                confidence=0.5 + i * 0.08,
                is_valid_format=True,
                needs_review=False,
                num_frames=i,
                timestamp=float(i),
            )
            assert rec.num_frames == i

        plates = query_plates(session, job_id=job.id, track_id=99)
        assert len(plates) == 1
        assert plates[0].num_frames == 5
        assert np.isclose(plates[0].confidence, 0.90)


def test_query_plates_filters() -> None:
    """Test query_plates with job_id and track_id filters."""
    engine = get_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        j1 = create_job(session, "v1.mp4", "s1")
        j2 = create_job(session, "v2.mp4", "s2")

        upsert_plate_read(
            session=session,
            job_id=j1.id,
            track_id=1,
            plate_text="2กก2222",
            display_text="2กก 2222",
            province="กรุงเทพมหานคร",
            confidence=0.9,
            is_valid_format=True,
            needs_review=False,
            num_frames=2,
            timestamp=1.0,
        )
        upsert_plate_read(
            session=session,
            job_id=j2.id,
            track_id=2,
            plate_text="3กก3333",
            display_text="3กก 3333",
            province="นนทบุรี",
            confidence=0.5,
            is_valid_format=False,
            needs_review=True,
            num_frames=1,
            timestamp=2.0,
        )

        res_j1 = query_plates(session, job_id=j1.id)
        assert len(res_j1) == 1
        assert res_j1[0].track_id == 1

        res_t2 = query_plates(session, track_id=2)
        assert len(res_t2) == 1
        assert res_t2[0].job_id == j2.id

"""Unit tests for privacy blurring and event dispatcher (Issue #66 / W12-3)."""

from __future__ import annotations

import numpy as np
import pytest
from sqlmodel import Session, select

from src.pipeline.events import (
    CrossingEventPayload,
    EventDispatcher,
    PlateReadPayload,
    StopEventPayload,
)
from src.pipeline.privacy import blur_plates, compute_bumper_fallback_box
from src.serving.db import get_engine, init_db
from src.serving.schemas import CrossingEvent, Job, PlateRead, StopEvent


def test_compute_bumper_fallback_box() -> None:
    """Test lower bumper calculation from vehicle bounding box."""
    veh_box = np.array([100.0, 200.0, 300.0, 600.0])  # w=200, h=400
    box = compute_bumper_fallback_box(veh_box, bottom_ratio=0.35)

    # bx1 = 100 + 0.1*200 = 120
    # bx2 = 300 - 0.1*200 = 280
    # by1 = 600 - 0.35*400 = 460
    # by2 = 600
    assert np.isclose(box[0], 120.0)
    assert np.isclose(box[1], 460.0)
    assert np.isclose(box[2], 280.0)
    assert np.isclose(box[3], 600.0)


def test_blur_plates_modifies_roi_and_preserves_outside() -> None:
    """Test that blur_plates alters target box and leaves outside pixels untouched."""
    # Create deterministic patterned image with alternating lines
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    for r in range(20, 60):
        frame[r, 20:60] = 255 if r % 2 == 0 else 0

    box = [20.0, 20.0, 60.0, 60.0]
    blurred = blur_plates(frame, [box], blur_strength=15, copy=True)

    # Ensure source was not mutated
    assert frame[20, 30, 0] == 255
    assert frame[21, 30, 0] == 0

    # Ensure blurred image changed inside ROI (alternating lines get smoothed)
    assert not np.array_equal(frame[20:60, 20:60], blurred[20:60, 20:60])

    # Ensure pixels strictly outside ROI are identical
    assert np.array_equal(frame[0:15, :], blurred[0:15, :])
    assert np.array_equal(frame[65:100, :], blurred[65:100, :])


def test_blur_plates_edge_cases() -> None:
    """Test boundary clamping, degenerate boxes, and invalid frames."""
    frame = np.ones((50, 50, 3), dtype=np.uint8) * 100

    # Box with negative coordinates and exceeding boundaries
    box_oob = [-20.0, -10.0, 80.0, 90.0]
    out = blur_plates(frame, [box_oob], blur_strength=11, copy=True)
    assert out.shape == frame.shape

    # Degenerate zero-size box
    box_zero = [20.0, 20.0, 20.0, 20.0]
    out_zero = blur_plates(frame, [box_zero], blur_strength=11, copy=True)
    assert np.array_equal(frame, out_zero)

    # Empty boxes
    out_empty = blur_plates(frame, [], blur_strength=11, copy=True)
    assert np.array_equal(frame, out_empty)

    # Invalid frame
    with pytest.raises(ValueError, match="Invalid frame array"):
        blur_plates(np.array([]), [box_oob])


def test_event_dispatcher_persistence() -> None:
    """Test asynchronous event dispatching into SQLite database."""
    engine = get_engine("sqlite:///:memory:")
    init_db(engine)

    # Create dummy job row for foreign key integrity
    with Session(engine) as session:
        job = Job(id="job-123", source_url="src.mp4", scene_id="scene_01")
        session.add(job)
        session.commit()

    dispatcher = EventDispatcher(engine=engine, max_queue_size=64)
    dispatcher.start()

    # Publish events
    ok1 = dispatcher.publish(
        CrossingEventPayload(
            job_id="job-123",
            track_id=1,
            line_id="line_main",
            class_name="car",
            direction="inbound",
            speed_kmh=50.0,
            frame_idx=10,
            timestamp=0.33,
        )
    )
    ok2 = dispatcher.publish(
        StopEventPayload(
            job_id="job-123",
            track_id=2,
            zone_id="zone_main",
            class_name="truck",
            dwell_duration_sec=7.0,
            speed_val=0.0,
            frame_idx=20,
            timestamp=0.66,
        )
    )
    ok3 = dispatcher.publish(
        PlateReadPayload(
            job_id="job-123",
            track_id=1,
            plate_text="1กก1111",
            display_text="1กก 1111",
            province="กรุงเทพมหานคร",
            confidence=0.92,
            is_valid_format=True,
            needs_review=False,
            num_frames=3,
            timestamp=0.33,
        )
    )
    assert ok1 and ok2 and ok3

    # Flush queue to ensure worker commits
    dispatcher.flush()
    dispatcher.stop()

    assert dispatcher.processed_events_count == 3
    assert dispatcher.dropped_events_count == 0

    # Verify rows in database
    with Session(engine) as session:
        crossings = session.exec(select(CrossingEvent)).all()
        stops = session.exec(select(StopEvent)).all()
        plates = session.exec(select(PlateRead)).all()

        assert len(crossings) == 1
        assert crossings[0].track_id == 1
        assert len(stops) == 1
        assert stops[0].dwell_duration_sec == 7.0
        assert len(plates) == 1
        assert plates[0].plate_text == "1กก1111"


def test_event_dispatcher_drop_when_full() -> None:
    """Test that event dispatcher does not block and records dropped events when full."""
    engine = get_engine("sqlite:///:memory:")
    init_db(engine)

    # Queue size 2, DO NOT start worker thread so queue fills up
    dispatcher = EventDispatcher(engine=engine, max_queue_size=2)

    payload = CrossingEventPayload(
        job_id="job-1",
        track_id=1,
        line_id="line_main",
        class_name="car",
        direction="inbound",
        speed_kmh=50.0,
        frame_idx=1,
        timestamp=0.1,
    )

    assert dispatcher.publish(payload) is True
    assert dispatcher.publish(payload) is True
    # Third item should be dropped immediately
    assert dispatcher.publish(payload) is False
    assert dispatcher.dropped_events_count == 1


def test_blur_plates_even_and_small_kernel_and_inverted_box() -> None:
    """Test blur_plates automatically sanitizes even or tiny kernels and ignores inverted boxes."""
    frame = np.full((60, 60, 3), 120, dtype=np.uint8)

    # 1. Even kernel size (20 -> adjusted to 21)
    res_even = blur_plates(frame, [[10.0, 10.0, 30.0, 30.0]], blur_strength=20, copy=True)
    assert res_even.shape == frame.shape

    # 2. Kernel size < 3 (0 -> adjusted to 3)
    res_small = blur_plates(frame, [[10.0, 10.0, 30.0, 30.0]], blur_strength=0, copy=True)
    assert res_small.shape == frame.shape

    # 3. Inverted bounding box (x2 < x1 or y2 < y1)
    inverted_box = [40.0, 40.0, 20.0, 20.0]
    res_inv = blur_plates(frame, [inverted_box], blur_strength=15, copy=True)
    assert np.array_equal(frame, res_inv)

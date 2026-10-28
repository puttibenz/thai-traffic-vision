"""Non-blocking event queue dispatcher for database persistence (Issue #66 / W12-3)."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass

from sqlalchemy.engine import Engine
from sqlmodel import Session

from src.serving.db import (
    add_crossing_event,
    add_stop_event,
    upsert_plate_read,
)
from src.serving.schemas import CrossingEvent, StopEvent

logger = logging.getLogger(__name__)


@dataclass
class CrossingEventPayload:
    """Payload for line crossing event."""

    job_id: str
    track_id: int
    line_id: str
    class_name: str
    direction: str
    speed_kmh: float | None
    frame_idx: int
    timestamp: float


@dataclass
class StopEventPayload:
    """Payload for stopped / dwell alert event."""

    job_id: str
    track_id: int
    zone_id: str
    class_name: str
    dwell_duration_sec: float
    speed_val: float
    frame_idx: int
    timestamp: float


@dataclass
class PlateReadPayload:
    """Payload for license plate consensus voting result."""

    job_id: str
    track_id: int
    plate_text: str
    display_text: str
    province: str
    confidence: float
    is_valid_format: bool
    needs_review: bool
    num_frames: int
    timestamp: float
    crop_path: str | None = None


PipelineEventPayload = CrossingEventPayload | StopEventPayload | PlateReadPayload


class EventDispatcher:
    """Asynchronous background event sink decoupling perception loop from database I/O."""

    def __init__(
        self,
        engine: Engine,
        max_queue_size: int = 512,
    ) -> None:
        """Initialize EventDispatcher.

        Args:
            engine: SQLAlchemy database engine.
            max_queue_size: Bounded queue capacity. Must be >= 1.
        """
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be >= 1")

        self.engine = engine
        self.max_queue_size = int(max_queue_size)
        self._queue: queue.Queue[PipelineEventPayload | None] = queue.Queue(
            maxsize=self.max_queue_size
        )
        self._dropped_events: int = 0
        self._processed_events: int = 0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def dropped_events_count(self) -> int:
        """Total number of events dropped due to queue congestion."""
        with self._lock:
            return self._dropped_events

    @property
    def processed_events_count(self) -> int:
        """Total number of events successfully persisted to database."""
        with self._lock:
            return self._processed_events

    def start(self) -> EventDispatcher:
        """Start worker thread."""
        if self._thread is not None and self._thread.is_alive():
            return self

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="EventDispatcherWorker",
            daemon=True,
        )
        self._thread.start()
        return self

    def publish(self, payload: PipelineEventPayload) -> bool:
        """Publish an event to the queue without blocking the caller thread.

        Args:
            payload: CrossingEventPayload, StopEventPayload, or PlateReadPayload.

        Returns:
            True if enqueued successfully, False if queue is full (event dropped).
        """
        try:
            self._queue.put_nowait(payload)
            return True
        except queue.Full:
            with self._lock:
                self._dropped_events += 1
            return False

    def _worker_loop(self) -> None:
        """Worker loop consuming events from queue and writing to SQLite."""
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break

            try:
                with Session(self.engine) as session:
                    if isinstance(item, CrossingEventPayload):
                        add_crossing_event(
                            session,
                            CrossingEvent(
                                job_id=item.job_id,
                                track_id=item.track_id,
                                line_id=item.line_id,
                                class_name=item.class_name,
                                direction=item.direction,
                                speed_kmh=item.speed_kmh,
                                frame_idx=item.frame_idx,
                                timestamp=item.timestamp,
                            ),
                        )
                    elif isinstance(item, StopEventPayload):
                        add_stop_event(
                            session,
                            StopEvent(
                                job_id=item.job_id,
                                track_id=item.track_id,
                                zone_id=item.zone_id,
                                class_name=item.class_name,
                                dwell_duration_sec=item.dwell_duration_sec,
                                speed_val=item.speed_val,
                                frame_idx=item.frame_idx,
                                timestamp=item.timestamp,
                            ),
                        )
                    elif isinstance(item, PlateReadPayload):
                        upsert_plate_read(
                            session=session,
                            job_id=item.job_id,
                            track_id=item.track_id,
                            plate_text=item.plate_text,
                            display_text=item.display_text,
                            province=item.province,
                            confidence=item.confidence,
                            is_valid_format=item.is_valid_format,
                            needs_review=item.needs_review,
                            num_frames=item.num_frames,
                            timestamp=item.timestamp,
                            crop_path=item.crop_path,
                        )
                with self._lock:
                    self._processed_events += 1
            except Exception as e:
                logger.error("Error persisting pipeline event: %s", e)
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = 5.0) -> None:
        """Block until all enqueued items are processed or timeout expires."""
        if self._thread is None or not self._thread.is_alive():
            return
        deadline = time.perf_counter() + max(0.0, timeout)
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks > 0:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    break
                self._queue.all_tasks_done.wait(timeout=remaining)

    def stop(self, timeout: float = 5.0) -> None:
        """Signal worker thread to exit and wait for shutdown."""
        self._stop_event.set()
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            self._thread = None

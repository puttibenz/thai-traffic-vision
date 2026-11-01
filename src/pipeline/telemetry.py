"""Structured Telemetry Recorder and Trace Logging for Real-Time Pipeline Observability.

Part of Issue #87 / W15-1.
Provides non-blocking, thread-safe JSON Lines structured telemetry recorder
and in-memory ring buffer for low-overhead health monitoring.
"""

from __future__ import annotations

import collections
import json
import logging
import math
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STANDARD_STAGE_KEYS = (
    "decode_ms",
    "detect_ms",
    "track_analytics_ms",
    "alpr_ms",
    "blur_ms",
)


@dataclass
class FrameTraceRecord:
    """Dataclass representing one frame telemetry measurement."""

    job_id: str
    frame_idx: int
    timestamp: float
    stage_durations: dict[str, float]
    fps: float
    reader_queue_depth: int = 0
    alpr_queue_depth: int = 0
    queue_depth: int | None = None
    active_tracks: int = 0
    dropped_frames: int = 0

    def __post_init__(self) -> None:
        """Populate default queue_depth if omitted."""
        if self.queue_depth is None:
            self.queue_depth = self.reader_queue_depth + self.alpr_queue_depth

    def to_dict(self) -> dict[str, Any]:
        """Convert trace record to standard dict format."""
        return asdict(self)


class TelemetryRecorder:
    """Thread-safe recorder writing frame metrics to JSON Lines and ring buffer."""

    def __init__(
        self,
        trace_path: str | Path = "runs/traces.jsonl",
        enabled: bool = True,
        flush_every_n: int = 10,
        max_memory_records: int = 300,
    ) -> None:
        """Initialize TelemetryRecorder.

        Args:
            trace_path: Destination path for JSON Lines telemetry log.
            enabled: If False, record_frame returns None with zero overhead.
            flush_every_n: Number of records to buffer before appending to disk.
            max_memory_records: Maximum number of recent records kept in ring buffer.
        """
        self._trace_path = Path(trace_path)
        self._enabled = bool(enabled)
        self._flush_every_n = max(1, int(flush_every_n))
        self._max_memory_records = max(1, int(max_memory_records))

        self._lock = threading.Lock()
        self._memory_buffer: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=self._max_memory_records
        )
        self._pending_lines: list[str] = []

        if self._enabled:
            try:
                self._trace_path.parent.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                logger.warning(
                    "Failed to create telemetry parent directory %s: %s",
                    self._trace_path.parent,
                    e,
                )

    @property
    def enabled(self) -> bool:
        """True if telemetry recording is active."""
        return self._enabled

    @property
    def trace_path(self) -> Path:
        """Destination Path for JSON Lines log."""
        return self._trace_path

    def _flush_unlocked(self) -> None:
        """Write pending lines to disk without acquiring lock (must be called with lock)."""
        if not self._pending_lines:
            return
        try:
            self._trace_path.parent.mkdir(parents=True, exist_ok=True)
            content = "\n".join(self._pending_lines) + "\n"
            with open(self._trace_path, mode="a", encoding="utf-8") as f:
                f.write(content)
        except OSError as e:
            logger.warning("Failed to write telemetry traces to %s: %s", self._trace_path, e)
        finally:
            self._pending_lines.clear()

    def record_frame(
        self,
        job_id: str,
        frame_idx: int,
        timestamp: float,
        stage_durations: dict[str, float],
        reader_queue_depth: int = 0,
        alpr_queue_depth: int = 0,
        active_tracks: int = 0,
        dropped_frames: int = 0,
    ) -> dict[str, Any] | None:
        """Record telemetry for a single video frame.

        Args:
            job_id: Job identifier string.
            frame_idx: Sequential frame index (non-negative integer).
            timestamp: Video timestamp in seconds.
            stage_durations: Mapping of stage names to duration in milliseconds.
            reader_queue_depth: Frames buffered in reader queue.
            alpr_queue_depth: Items pending in async ALPR worker queue.
            active_tracks: Count of active vehicle tracks in current frame.
            dropped_frames: Cumulative count of dropped frames.

        Returns:
            Dictionary matching FrameTraceRecord schema, or None if disabled.
        """
        if not self._enabled:
            return None

        durations_clean: dict[str, float] = {}
        for k in STANDARD_STAGE_KEYS:
            v = stage_durations.get(k, 0.0)
            if v is None or math.isnan(v) or v < 0.0:
                durations_clean[k] = 0.0
            else:
                durations_clean[k] = float(round(float(v), 3))

        raw_total = stage_durations.get("total_ms")
        if raw_total is not None and not math.isnan(raw_total) and raw_total > 0.0:
            total_ms = float(round(float(raw_total), 3))
        else:
            computed_total = (
                durations_clean["decode_ms"]
                + durations_clean["detect_ms"]
                + durations_clean["track_analytics_ms"]
                + durations_clean["blur_ms"]
            )
            total_ms = float(round(computed_total, 3))
        durations_clean["total_ms"] = total_ms

        fps = float(round(1000.0 / total_ms, 2)) if total_ms > 0.0 else 0.0

        rq = max(0, int(reader_queue_depth))
        aq = max(0, int(alpr_queue_depth))
        qd = rq + aq
        at = max(0, int(active_tracks))
        df = max(0, int(dropped_frames))
        f_idx = max(0, int(frame_idx))

        ts_clean = (
            float(round(float(timestamp), 4))
            if not (math.isnan(timestamp) or timestamp < 0.0)
            else 0.0
        )

        record_dict: dict[str, Any] = {
            "job_id": str(job_id),
            "frame_idx": f_idx,
            "timestamp": ts_clean,
            "stage_durations": durations_clean,
            "fps": fps,
            "reader_queue_depth": rq,
            "alpr_queue_depth": aq,
            "queue_depth": qd,
            "active_tracks": at,
            "dropped_frames": df,
        }

        line = json.dumps(record_dict, ensure_ascii=False)
        with self._lock:
            self._memory_buffer.append(record_dict)
            self._pending_lines.append(line)
            if len(self._pending_lines) >= self._flush_every_n:
                self._flush_unlocked()

        return record_dict

    def flush(self) -> None:
        """Flush any pending buffered lines to disk."""
        with self._lock:
            self._flush_unlocked()

    def get_recent(
        self,
        limit: int = 100,
        job_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve recent telemetry records from in-memory ring buffer.

        Args:
            limit: Maximum number of records to return.
            job_id: Optional filter for specific job ID.

        Returns:
            List of telemetry records ordered chronologically (oldest to newest).
        """
        bounded_limit = max(1, min(int(limit), self._max_memory_records))
        with self._lock:
            items = list(self._memory_buffer)

        if job_id is not None:
            items = [r for r in items if r.get("job_id") == job_id]

        return items[-bounded_limit:]

    def close(self) -> None:
        """Flush remaining lines and close recorder."""
        self.flush()


def read_recent_traces_from_file(
    trace_path: str | Path = "runs/traces.jsonl",
    limit: int = 100,
    job_id: str | None = None,
) -> list[dict[str, Any]]:
    """Read recent telemetry trace records from disk file.

    Args:
        trace_path: Path to JSON Lines traces file.
        limit: Maximum number of records to return.
        job_id: Optional job ID filter.

    Returns:
        List of trace records ordered chronologically. Returns empty list if file missing.
    """
    p = Path(trace_path)
    if not p.exists() or not p.is_file():
        return []

    bounded_limit = max(1, min(int(limit), 1000))
    records: list[dict[str, Any]] = []

    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue
                try:
                    data = json.loads(line_str)
                    if not isinstance(data, dict):
                        continue
                    if "job_id" not in data or "frame_idx" not in data:
                        logger.warning("Skipping malformed telemetry line in %s", trace_path)
                        continue
                    if job_id is not None and data.get("job_id") != job_id:
                        continue
                    records.append(data)
                except Exception:
                    logger.warning("Skipping malformed telemetry line in %s", trace_path)
                    continue
    except OSError as e:
        logger.warning("Failed to read telemetry trace file %s: %s", trace_path, e)
        return []

    return records[-bounded_limit:]

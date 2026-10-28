"""Threaded FrameReader with drop-oldest queue and auto-reconnect (Issue #64 / W12-1).

Provides high-throughput non-blocking video ingestion for MP4 files and RTSP/HTTP streams.
Maintains bounded queue with drop-oldest policy to preserve real-time low latency.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np


def is_stream_url(source: str | int | Path) -> bool:
    """Check if source string represents an RTSP/HTTP network stream."""
    if isinstance(source, str):
        s = source.strip().lower()
        return s.startswith(("rtsp://", "rtsps://", "http://", "https://"))
    return False


class FrameReader:
    """Threaded video frame reader with drop-oldest bounded queue."""

    def __init__(
        self,
        source: str | int | Path,
        queue_size: int = 64,
        reconnect_delay: float = 2.0,
        max_reconnect_attempts: int = 5,
        realtime_pacing: bool = False,
        capture_factory: Callable[[str | int], cv2.VideoCapture] | None = None,
    ) -> None:
        """Initialize FrameReader.

        Args:
            source: Path to video file, webcam device index, or RTSP/HTTP URL.
            queue_size: Maximum buffer capacity. Must be >= 1.
            reconnect_delay: Initial retry delay in seconds for stream reconnect. Must be >= 0.0.
            max_reconnect_attempts: Maximum retry count for streams. Must be >= 0.
            realtime_pacing: If True, paces frame reading to source FPS.
            capture_factory: Optional callable returning a cv2.VideoCapture compatible object.

        Raises:
            ValueError: If parameters are outside valid ranges.
        """
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        if reconnect_delay < 0.0:
            raise ValueError("reconnect_delay must be >= 0.0")
        if max_reconnect_attempts < 0:
            raise ValueError("max_reconnect_attempts must be >= 0")

        self.source = str(source) if isinstance(source, Path) else source
        self.queue_size = int(queue_size)
        self.reconnect_delay = float(reconnect_delay)
        self.max_reconnect_attempts = int(max_reconnect_attempts)
        self.realtime_pacing = bool(realtime_pacing)
        self.capture_factory = (
            capture_factory if capture_factory is not None else cv2.VideoCapture
        )

        self._queue: queue.Queue[tuple[bool, np.ndarray | None, float]] = queue.Queue(
            maxsize=self.queue_size
        )
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._dropped_frames: int = 0
        self._fps: float = 30.0
        self._frame_size: tuple[int, int] = (0, 0)
        self._eof: bool = False
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._frame_idx: int = 0

    @property
    def fps(self) -> float:
        """Video frame rate in frames per second."""
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        """Frame resolution as (width, height)."""
        return self._frame_size

    @property
    def is_alive(self) -> bool:
        """True if the worker thread is currently active."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def dropped_frames_count(self) -> int:
        """Total number of dropped frames due to full buffer (slow consumer)."""
        with self._lock:
            return self._dropped_frames

    def _open_capture(self) -> cv2.VideoCapture:
        """Instantiate and open the video capture device/stream."""
        return self.capture_factory(self.source)

    def start(self) -> FrameReader:
        """Start worker thread and begin reading video frames.

        Returns:
            Self instance for method chaining.

        Raises:
            RuntimeError: If video source cannot be opened initially.
        """
        if self.is_alive:
            return self

        self._stop_event.clear()
        self._eof = False
        self._frame_idx = 0

        cap = self._open_capture()
        if cap is None or not cap.isOpened():
            if not is_stream_url(self.source):
                raise RuntimeError(f"Failed to open video source: {self.source}")

            # Stream auto-reconnect attempt on start
            connected = False
            for attempt in range(self.max_reconnect_attempts):
                delay = self.reconnect_delay * (2**attempt)
                if self._stop_event.wait(delay):
                    break
                cap = self._open_capture()
                if cap is not None and cap.isOpened():
                    connected = True
                    break
            if not connected:
                msg = (
                    f"Failed to connect to stream after "
                    f"{self.max_reconnect_attempts} attempts: {self.source}"
                )
                raise RuntimeError(msg)

        fps_val = cap.get(cv2.CAP_PROP_FPS)
        if fps_val <= 0.0 or np.isnan(fps_val) or fps_val > 240.0:
            fps_val = 30.0
        self._fps = float(fps_val)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._frame_size = (width, height)
        self._cap = cap

        self._thread = threading.Thread(
            target=self._worker_loop,
            name=f"FrameReader-{self.source}",
            daemon=True,
        )
        self._thread.start()
        return self

    def _worker_loop(self) -> None:
        """Continuous background loop reading frames from capture into queue."""
        try:
            while not self._stop_event.is_set():
                t_start = time.perf_counter()
                if self._cap is None:
                    break

                ret, frame = self._cap.read()
                if ret and frame is not None:
                    timestamp_sec = self._frame_idx / max(self._fps, 1e-4)
                    self._frame_idx += 1
                    item: tuple[bool, np.ndarray | None, float] = (
                        True,
                        frame,
                        timestamp_sec,
                    )

                    # Drop-oldest queue strategy
                    try:
                        self._queue.put_nowait(item)
                    except queue.Full:
                        try:
                            self._queue.get_nowait()
                            with self._lock:
                                self._dropped_frames += 1
                        except queue.Empty:
                            pass
                        try:
                            self._queue.put_nowait(item)
                        except queue.Full:
                            with self._lock:
                                self._dropped_frames += 1

                    if self.realtime_pacing:
                        t_elapsed = time.perf_counter() - t_start
                        sleep_dur = max(0.0, (1.0 / self._fps) - t_elapsed)
                        if sleep_dur > 0:
                            if self._stop_event.wait(sleep_dur):
                                break
                else:
                    # End of file or stream disconnect
                    if not is_stream_url(self.source):
                        self._eof = True
                        break

                    # Network stream reconnection loop
                    reconnected = False
                    for attempt in range(self.max_reconnect_attempts):
                        if self._stop_event.is_set():
                            break
                        delay = self.reconnect_delay * (2**attempt)
                        if self._stop_event.wait(delay):
                            break
                        if self._cap is not None:
                            try:
                                self._cap.release()
                            except Exception:
                                pass
                        new_cap = self._open_capture()
                        if new_cap is not None and new_cap.isOpened():
                            self._cap = new_cap
                            reconnected = True
                            break

                    if not reconnected:
                        self._eof = True
                        break
        finally:
            self._eof = True
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

    def read(
        self, timeout: float | None = 1.0
    ) -> tuple[bool, np.ndarray | None, float]:
        """Read the next available frame from the buffer.

        Args:
            timeout: Maximum seconds to wait for frame. None blocks indefinitely.

        Returns:
            Tuple of (success, frame_bgr, timestamp_sec).
            Returns (False, None, -1.0) on EOF or timeout.
        """
        if self._eof and self._queue.empty():
            return (False, None, -1.0)

        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return (False, None, -1.0)

    def stop(self) -> None:
        """Stop worker thread and release capture resources."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
            self._thread = None

        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        # Drain queue
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def __enter__(self) -> FrameReader:
        """Context manager entry; starts reading immediately."""
        return self.start()

    def __exit__(
        self, exc_type: object, exc_val: object, exc_tb: object
    ) -> None:
        """Context manager exit; ensures cleanup."""
        self.stop()

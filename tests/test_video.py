"""Unit tests for FrameReader and stream handling (Issue #64 / W12-1)."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from src.core.video import FrameReader, is_stream_url


def create_synthetic_video(
    output_path: Path, num_frames: int = 15, width: int = 320, height: int = 240, fps: float = 30.0
) -> Path:
    """Create a small dummy MP4 video file for testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    for i in range(num_frames):
        # Color each frame slightly differently with frame number encoded in top-left pixel
        frame = np.full((height, width, 3), (i * 10) % 256, dtype=np.uint8)
        frame[0, 0] = [i, 0, 0]
        writer.write(frame)
    writer.release()
    return output_path


def test_is_stream_url() -> None:
    """Test URL protocol detection."""
    assert is_stream_url("rtsp://localhost:8554/traffic") is True
    assert is_stream_url("RTSPS://example.com/live") is True
    assert is_stream_url("http://192.168.1.10:8080/video") is True
    assert is_stream_url("https://example.com/hls/stream.m3u8") is True
    assert is_stream_url("sample.mp4") is False
    assert is_stream_url("/path/to/video.mp4") is False
    assert is_stream_url(0) is False
    assert is_stream_url(Path("video.mp4")) is False


def test_frame_reader_invalid_params() -> None:
    """Test parameter validation in FrameReader __init__."""
    with pytest.raises(ValueError, match="queue_size"):
        FrameReader("sample.mp4", queue_size=0)

    with pytest.raises(ValueError, match="reconnect_delay"):
        FrameReader("sample.mp4", reconnect_delay=-1.0)

    with pytest.raises(ValueError, match="max_reconnect_attempts"):
        FrameReader("sample.mp4", max_reconnect_attempts=-1)


def test_frame_reader_nonexistent_local_file() -> None:
    """Test that a non-existent local file raises RuntimeError on start."""
    reader = FrameReader("non_existent_file_xyz123.mp4")
    with pytest.raises(RuntimeError, match="Failed to open"):
        reader.start()


def test_frame_reader_read_synthetic_video(tmp_path: Path) -> None:
    """Test reading all frames from a valid local video file."""
    video_path = create_synthetic_video(tmp_path / "test_read.mp4", num_frames=10)

    with FrameReader(video_path, queue_size=32, realtime_pacing=False) as reader:
        assert reader.fps > 0
        assert reader.frame_size == (320, 240)
        assert reader.is_alive is True

        read_frames = []
        while True:
            ret, frame, ts = reader.read(timeout=0.5)
            if not ret or frame is None:
                break
            read_frames.append((frame, ts))

        assert len(read_frames) == 10
        # Check monotonic timestamps
        timestamps = [ts for _, ts in read_frames]
        assert all(t2 > t1 for t1, t2 in zip(timestamps[:-1], timestamps[1:], strict=False))

    assert reader.is_alive is False


def test_frame_reader_drop_oldest_slow_consumer(tmp_path: Path) -> None:
    """Test that queue drops oldest frames when consumer is slower than producer."""
    video_path = create_synthetic_video(tmp_path / "test_drop.mp4", num_frames=30)

    # Tiny queue_size=4, read nothing while producer finishes
    reader = FrameReader(video_path, queue_size=4, realtime_pacing=False)
    reader.start()

    # Wait for producer thread to finish pushing 30 frames
    time.sleep(0.5)

    assert reader.dropped_frames_count > 0

    # Consume whatever is left in the queue
    ret, frame, ts = reader.read(timeout=0.5)
    assert ret is True
    assert frame is not None

    reader.stop()
    assert reader.is_alive is False


def test_frame_reader_stream_reconnect_mock() -> None:
    """Test stream reconnection retry with mock VideoCapture."""
    fail_mock = MagicMock()
    fail_mock.isOpened.return_value = False

    factory = MagicMock(return_value=fail_mock)

    reader = FrameReader(
        "rtsp://fake-stream-url:8554/live",
        queue_size=8,
        reconnect_delay=0.01,
        max_reconnect_attempts=3,
        capture_factory=factory,
    )

    with pytest.raises(RuntimeError, match="Failed to connect"):
        reader.start()

    # Initial open + 3 reconnect attempts = 4 attempts total
    assert factory.call_count == 4


def test_frame_reader_stop_idempotent(tmp_path: Path) -> None:
    """Test that calling stop() multiple times does not raise errors."""
    video_path = create_synthetic_video(tmp_path / "test_stop.mp4", num_frames=5)
    reader = FrameReader(video_path)
    reader.start()
    reader.stop()
    reader.stop()
    assert reader.is_alive is False

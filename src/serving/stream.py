"""MJPEG multipart live streaming generator (Issue #68 / W12-5)."""

from __future__ import annotations

import time
from collections.abc import Iterator

import cv2
import numpy as np

from src.pipeline.engine import PipelineEngine


def encode_jpeg_frame(frame_bgr: np.ndarray, quality: int = 80) -> bytes:
    """Encode BGR image array into JPEG compressed byte sequence.

    Args:
        frame_bgr: OpenCV image array (H, W, 3) uint8.
        quality: JPEG compression quality factor between 10 and 100.

    Returns:
        Encoded JPEG byte string starting with JPEG SOI marker b'\\xff\\xd8'.

    Raises:
        ValueError: If image encoding fails.
    """
    q = int(np.clip(quality, 10, 100))
    ret, buf = cv2.imencode(
        ".jpg",
        frame_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), q],
    )
    if not ret or buf is None:
        raise ValueError("Failed to encode frame as JPEG")
    return buf.tobytes()


def mjpeg_stream_generator(
    engine: PipelineEngine,
    fps_limit: float = 25.0,
    max_frames: int | None = None,
) -> Iterator[bytes]:
    """Yield multipart MJPEG chunks from the active PipelineEngine frame buffer.

    Args:
        engine: Active PipelineEngine instance.
        fps_limit: Maximum streaming frame rate.
        max_frames: Optional maximum frame limit before closing stream.

    Yields:
        Multipart boundary bytes containing JPEG payload.
    """
    delay = 1.0 / max(fps_limit, 1.0)
    emitted = 0

    while True:
        frame = engine.get_latest_frame()
        if frame is not None:
            jpeg_bytes = encode_jpeg_frame(frame)
            header = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
            yield header + jpeg_bytes + b"\r\n"
            emitted += 1
            if max_frames is not None and emitted >= max_frames:
                break
        elif not engine.is_running:
            break

        time.sleep(delay)

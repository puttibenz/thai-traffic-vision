"""Unit tests for pipeline benchmark profiler and latency statistics (Issue #75 / W13-5)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from scripts.benchmark_pipeline import (
    benchmark_single_config,
    compute_latency_stats,
)


def create_test_video(path: Path, num_frames: int = 10, w: int = 640, h: int = 480) -> Path:
    """Create a minimal test video for benchmarking."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    for _ in range(num_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_compute_latency_stats_empty() -> None:
    """Verify compute_latency_stats handles empty list cleanly."""
    stats = compute_latency_stats([])
    assert stats["count"] == 0
    assert stats["mean"] == 0.0
    assert stats["p50"] == 0.0
    assert stats["max"] == 0.0


def test_compute_latency_stats_values() -> None:
    """Verify percentile and mean computations on known values."""
    samples = [10.0, 20.0, 30.0, 40.0, 50.0]
    stats = compute_latency_stats(samples)
    assert stats["count"] == 5
    assert stats["mean"] == 30.0
    assert stats["min"] == 10.0
    assert stats["max"] == 50.0
    assert stats["p50"] == 30.0


def test_benchmark_single_config_looping(tmp_path: Path) -> None:
    """Verify benchmark loops through short video and captures all stage metrics."""
    test_vid = create_test_video(tmp_path / "bench_test.mp4", num_frames=5)
    scene_cfg = "configs/scenes/scene_01_cctv.json"

    res = benchmark_single_config(
        video_path=test_vid,
        scene_config_path=scene_cfg,
        backend="pytorch_fp32",
        device="cpu",
        warmup_frames=2,
        benchmark_frames=8,  # requires looping video past 5 frames
        privacy_mode=True,
    )

    assert res["backend"] == "pytorch_fp32"
    assert res["benchmark_frames"] == 8
    assert res["fps"] > 0.0
    assert "t_decode_ms" in res["stages_ms"]
    assert "t_detect_ms" in res["stages_ms"]
    assert "t_track_analytics_ms" in res["stages_ms"]
    assert "t_draw_privacy_ms" in res["stages_ms"]
    assert res["stages_ms"]["t_decode_ms"]["count"] == 8

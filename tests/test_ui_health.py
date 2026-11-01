"""Unit and contract tests for Streamlit UI System Health and Telemetry.

Issue #88 / W15-2.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from src.ui.app import (
    api_fetch_telemetry,
    compute_telemetry_health_summary,
    format_stage_latency_dataframe,
)


def test_compute_telemetry_health_summary_thresholds() -> None:
    """Verify health status categorization logic based on FPS, queue depth, and frame drops."""
    # 1. Idle (empty)
    idle = compute_telemetry_health_summary([])
    assert idle["status"] == "idle"
    assert "Idle" in idle["status_label"]
    assert idle["instant_fps"] == 0.0

    # 2. Healthy: >= 15 FPS, no drops, low queue
    rec_healthy = [
        {
            "frame_idx": 1,
            "fps": 22.5,
            "dropped_frames": 0,
            "reader_queue_depth": 2,
            "alpr_queue_depth": 5,
            "stage_durations": {"total_ms": 44.4},
        }
    ]
    healthy = compute_telemetry_health_summary(rec_healthy)
    assert healthy["status"] == "healthy"
    assert healthy["instant_fps"] == 22.5

    # 3. Degraded: 5.0 <= FPS < 15.0
    rec_deg_fps = [
        {
            "frame_idx": 1,
            "fps": 12.0,
            "dropped_frames": 0,
            "reader_queue_depth": 1,
            "alpr_queue_depth": 10,
            "stage_durations": {"total_ms": 83.3},
        }
    ]
    deg_fps = compute_telemetry_health_summary(rec_deg_fps)
    assert deg_fps["status"] == "degraded"

    # 4. Degraded: ALPR queue >= 64
    rec_deg_q = [
        {
            "frame_idx": 1,
            "fps": 25.0,
            "dropped_frames": 0,
            "reader_queue_depth": 5,
            "alpr_queue_depth": 64,
            "stage_durations": {"total_ms": 40.0},
        }
    ]
    deg_q = compute_telemetry_health_summary(rec_deg_q)
    assert deg_q["status"] == "degraded"

    # 5. Critical: FPS < 5.0
    rec_crit_fps = [
        {
            "frame_idx": 1,
            "fps": 4.5,
            "dropped_frames": 0,
            "reader_queue_depth": 0,
            "alpr_queue_depth": 0,
            "stage_durations": {"total_ms": 222.2},
        }
    ]
    crit_fps = compute_telemetry_health_summary(rec_crit_fps)
    assert crit_fps["status"] == "critical"

    # 6. Critical: dropped_frames > 0
    rec_crit_drop = [
        {
            "frame_idx": 1,
            "fps": 28.0,
            "dropped_frames": 1,
            "reader_queue_depth": 0,
            "alpr_queue_depth": 0,
            "stage_durations": {"total_ms": 35.7},
        }
    ]
    crit_drop = compute_telemetry_health_summary(rec_crit_drop)
    assert crit_drop["status"] == "critical"


def test_format_stage_latency_dataframe_empty_and_populated() -> None:
    """Verify DataFrame formatting from raw telemetry records."""
    expected_cols = [
        "decode_ms",
        "detect_ms",
        "track_analytics_ms",
        "alpr_ms",
        "blur_ms",
    ]

    # 1. Empty input
    df_empty = format_stage_latency_dataframe([])
    assert isinstance(df_empty, pd.DataFrame)
    assert list(df_empty.columns) == expected_cols
    assert len(df_empty) == 0

    # 2. Populated input
    sample = [
        {
            "frame_idx": 10,
            "fps": 30.5,
            "stage_durations": {
                "decode_ms": 1.5,
                "detect_ms": 12.0,
                "track_analytics_ms": 2.5,
                "alpr_ms": 18.0,
                "blur_ms": 0.8,
                "total_ms": 34.8,
            },
        }
    ]
    df_pop = format_stage_latency_dataframe(sample)
    assert len(df_pop) == 1
    assert df_pop.index.name == "frame_idx"
    assert df_pop.index[0] == 10
    assert list(df_pop.columns) == expected_cols
    assert np.isclose(df_pop.iloc[0]["detect_ms"], 12.0)


def test_api_fetch_telemetry_mock_transport() -> None:
    """Verify api_fetch_telemetry helper with mock HTTP responses."""
    fake_traces = [
        {"frame_idx": 1, "fps": 28.0, "stage_durations": {"total_ms": 35.7}},
        {"frame_idx": 2, "fps": 29.5, "stage_durations": {"total_ms": 33.9}},
    ]

    def handler_ok(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "telemetry/recent" in url_str:
            return httpx.Response(200, json=fake_traces)
        return httpx.Response(404, json={"detail": "not found"})

    client_ok = httpx.Client(transport=httpx.MockTransport(handler_ok))

    # Successful fetch
    records = api_fetch_telemetry(client_ok, "http://testserver", limit=50)
    assert len(records) == 2
    assert records[0]["frame_idx"] == 1
    assert records[1]["fps"] == 29.5

    # Failing fetch (server error)
    def handler_err(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"detail": "server error"})

    client_err = httpx.Client(transport=httpx.MockTransport(handler_err))
    err_records = api_fetch_telemetry(client_err, "http://testserver")
    assert err_records == []


def test_ui_ast_decoupling_guard() -> None:
    """Verify UI module adheres to strict decoupling contract: zero heavy ML runtime imports."""
    app_path = Path(__file__).parent.parent / "src" / "ui" / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))

    forbidden_modules = {
        "torch",
        "ultralytics",
        "cv2",
        "onnxruntime",
        "easyocr",
        "src.pipeline.engine",
    }

    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.add(node.module)

    for forbidden in forbidden_modules:
        assert (
            forbidden not in imported_names
        ), f"Strict Decoupling Violation: {forbidden} must not be imported in src/ui/app.py!"


def test_apptest_system_health_tab_renders(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Streamlit AppTest renders both tabs without errors when telemetry is present."""
    from streamlit.testing.v1 import AppTest

    fake_traces = [
        {
            "job_id": "job-smoke",
            "frame_idx": i,
            "fps": 25.0,
            "reader_queue_depth": 0,
            "alpr_queue_depth": 0,
            "dropped_frames": 0,
            "active_tracks": 2,
            "stage_durations": {
                "decode_ms": 1.0,
                "detect_ms": 15.0,
                "track_analytics_ms": 2.0,
                "alpr_ms": 0.0,
                "blur_ms": 1.0,
                "total_ms": 40.0,
            },
        }
        for i in range(1, 4)
    ]

    def mock_get(self: httpx.Client, url: Any, **kwargs: Any) -> httpx.Response:
        url_str = str(url)
        if "health/ready" in url_str:
            return httpx.Response(
                200, json={"status": "ready", "active_jobs": 1, "active_job_id": "job-smoke"}
            )
        if "telemetry/recent" in url_str:
            return httpx.Response(200, json=fake_traces)
        return httpx.Response(200, json=[])

    monkeypatch.setattr(httpx.Client, "get", mock_get)

    app_path = Path(__file__).parent.parent / "src" / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=5)

    assert len(at.error) == 0, f"Unexpected UI errors: {[e.value for e in at.error]}"
    assert len(at.tabs) == 2

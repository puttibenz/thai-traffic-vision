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

from src.ui.app import (
    api_fetch_telemetry,
    compute_telemetry_health_summary,
    format_stage_latency_dataframe,
)


def test_compute_telemetry_health_summary_empty() -> None:
    """Verify health summary calculation with empty record list."""
    summary = compute_telemetry_health_summary([])
    assert summary["mean_fps"] == 0.0
    assert summary["mean_total_ms"] == 0.0
    assert summary["p95_total_ms"] == 0.0
    assert summary["mean_reader_q"] == 0.0
    assert summary["mean_alpr_q"] == 0.0
    assert summary["total_dropped_frames"] == 0
    assert summary["stage_means_ms"] == {}


def test_compute_telemetry_health_summary_populated() -> None:
    """Verify aggregate health summary metrics on a populated telemetry trace sample."""
    sample_records: list[dict[str, Any]] = [
        {
            "frame_idx": i,
            "fps": 20.0 + i,
            "reader_queue_depth": i % 3,
            "alpr_queue_depth": (i + 1) % 2,
            "dropped_frames": i // 3,
            "stage_durations": {
                "decode_ms": 2.0,
                "detect_ms": 15.0 + i,
                "track_analytics_ms": 3.0,
                "alpr_ms": 10.0,
                "blur_ms": 1.0,
                "total_ms": 31.0 + i,
            },
        }
        for i in range(1, 11)
    ]

    summary = compute_telemetry_health_summary(sample_records)
    # fps from 21 to 30 -> mean 25.5
    assert summary["mean_fps"] == 25.5
    # total_ms from 32 to 41 -> mean 36.5
    assert summary["mean_total_ms"] == 36.5
    assert summary["p95_total_ms"] > 39.0
    assert summary["total_dropped_frames"] == 3
    assert summary["stage_means_ms"]["decode_ms"] == 2.0
    assert summary["stage_means_ms"]["detect_ms"] == 20.5
    assert summary["stage_means_ms"]["track_analytics_ms"] == 3.0
    assert summary["stage_means_ms"]["blur_ms"] == 1.0


def test_format_stage_latency_dataframe() -> None:
    """Verify DataFrame formatting from raw telemetry records."""
    expected_cols = [
        "frame_idx",
        "decode_ms",
        "detect_ms",
        "track_analytics_ms",
        "alpr_ms",
        "blur_ms",
        "total_ms",
        "fps",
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
    assert df_pop.iloc[0]["frame_idx"] == 10
    assert np.isclose(df_pop.iloc[0]["detect_ms"], 12.0)
    assert np.isclose(df_pop.iloc[0]["fps"], 30.5)


def test_api_fetch_telemetry_mock() -> None:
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

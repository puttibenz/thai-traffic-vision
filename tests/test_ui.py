"""Unit tests for Streamlit UI module helpers and contracts (Issue #82 / W14-1)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from src.ui.app import (
    aggregate_crossing_counts_by_bucket,
    api_fetch_events,
    api_fetch_plate_crop_bytes,
    api_fetch_plates,
    api_get_ready,
    api_start_job,
    api_stop_job,
    bgr_to_rgb,
    build_mjpeg_html,
    compute_summary_metrics,
    get_api_urls,
    get_http_client,
)


def test_get_api_urls_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify internal and public API URL resolutions with defaults and environment overrides."""
    monkeypatch.delenv("INTERNAL_API_URL", raising=False)
    monkeypatch.delenv("PUBLIC_API_URL", raising=False)
    monkeypatch.delenv("API_BASE_URL", raising=False)

    internal_def, public_def = get_api_urls()
    assert internal_def == "http://localhost:8000"
    assert public_def == "http://localhost:8000"

    monkeypatch.setenv("INTERNAL_API_URL", "http://api:8000/")
    monkeypatch.setenv("PUBLIC_API_URL", "http://myhost:8000/")
    internal_env, public_env = get_api_urls()
    assert internal_env == "http://api:8000"
    assert public_env == "http://myhost:8000"


def test_bgr_to_rgb_conversion_and_invalid_shape() -> None:
    """Verify BGR to RGB color conversion and strict dimension validation."""
    # Synthetic 2x2 BGR image: pure blue pixel (255, 0, 0)
    bgr_img = np.zeros((2, 2, 3), dtype=np.uint8)
    bgr_img[0, 0] = [255, 0, 0]  # B=255, G=0, R=0

    rgb_img = bgr_to_rgb(bgr_img)
    assert rgb_img.shape == (2, 2, 3)
    # In RGB, pure blue should be R=0, G=0, B=255
    assert list(rgb_img[0, 0]) == [0, 0, 255]

    # Invalid input shapes
    with pytest.raises(ValueError, match="Expected"):
        bgr_to_rgb(np.zeros((10, 10), dtype=np.uint8))  # 2D grayscale

    with pytest.raises(ValueError, match="Expected"):
        bgr_to_rgb(np.zeros((10, 10, 4), dtype=np.uint8))  # 4-channel BGRA

    with pytest.raises(ValueError, match="Expected"):
        bgr_to_rgb(np.array([], dtype=np.uint8))


def test_aggregate_crossing_counts_by_bucket_empty_and_populated() -> None:
    """Verify time bucket aggregation over 5-min window for line crossing events."""
    # 1. Empty events
    assert aggregate_crossing_counts_by_bucket([]) == {}

    # 2. Non-crossing events only
    stop_only = [{"event_type": "stop", "timestamp": 10.0, "class_name": "car"}]
    assert aggregate_crossing_counts_by_bucket(stop_only) == {}

    # 3. Populated events spanning different times
    events: list[dict[str, Any]] = [
        {"event_type": "crossing", "timestamp": 12.0, "class_name": "car"},
        {"event_type": "crossing", "timestamp": 18.0, "class_name": "car"},
        {"event_type": "crossing", "timestamp": 15.0, "class_name": "motorcycle"},
        {"event_type": "crossing", "timestamp": 25.0, "class_name": "pickup"},
        {"event_type": "stop", "timestamp": 26.0, "class_name": "bus"},
    ]
    buckets = aggregate_crossing_counts_by_bucket(events, bucket_sec=10.0, window_sec=300.0)
    assert 10 in buckets
    assert 20 in buckets
    assert buckets[10]["car"] == 2
    assert buckets[10]["motorcycle"] == 1
    assert buckets[10]["pickup"] == 0
    assert buckets[20]["pickup"] == 1

    # 4. Events older than window_sec should be filtered out
    old_event = {"event_type": "crossing", "timestamp": 5.0, "class_name": "car"}
    new_event = {"event_type": "crossing", "timestamp": 400.0, "class_name": "car"}
    b_window = aggregate_crossing_counts_by_bucket(
        [old_event, new_event], bucket_sec=10.0, window_sec=300.0
    )
    assert 0 not in b_window  # 5.0 is older than 400 - 300 = 100
    assert 400 in b_window


def test_compute_summary_metrics_edge_cases() -> None:
    """Verify KPI computations under normal and empty edge cases."""
    # Empty case
    kpi_empty = compute_summary_metrics([], [])
    assert kpi_empty["total_crossings"] == 0
    assert kpi_empty["avg_speed_kmh"] == 0.0
    assert kpi_empty["total_stops"] == 0
    assert kpi_empty["total_plates"] == 0
    assert kpi_empty["needs_review_count"] == 0

    # Populated case
    events: list[dict[str, Any]] = [
        {"event_type": "crossing", "speed_kmh": 40.0},
        {"event_type": "crossing", "speed_kmh": 60.0},
        {"event_type": "crossing", "speed_kmh": None},  # No speed
        {"event_type": "stop", "dwell_duration_sec": 5.0},
    ]
    plates: list[dict[str, Any]] = [
        {"id": 1, "needs_review": False},
        {"id": 2, "needs_review": True},
        {"id": 3, "needs_review": True},
    ]
    kpi = compute_summary_metrics(events, plates)
    assert kpi["total_crossings"] == 3
    assert kpi["avg_speed_kmh"] == 50.0  # (40 + 60) / 2
    assert kpi["total_stops"] == 1
    assert kpi["total_plates"] == 3
    assert kpi["needs_review_count"] == 2


def test_build_mjpeg_html_contains_stream_endpoint() -> None:
    """Verify build_mjpeg_html generates correct <img> tag with job_id stream URL."""
    html = build_mjpeg_html("http://localhost:8000", "job-1234")
    assert '<img src="http://localhost:8000/v1/stream/job-1234"' in html


def test_api_helpers_with_mock_transport() -> None:
    """Verify API client helpers using httpx.MockTransport."""
    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "/health/ready" in url_str:
            return httpx.Response(
                200, json={"status": "ready", "active_jobs": 1, "active_job_id": "job-abc"}
            )
        if "/v1/jobs/job-abc" in url_str and request.method == "DELETE":
            return httpx.Response(200, json={"id": "job-abc", "status": "completed"})
        if "/v1/jobs" in url_str and request.method == "POST":
            return httpx.Response(201, json={"id": "job-xyz", "status": "running"})
        if "/v1/events" in url_str:
            return httpx.Response(
                200,
                json=[{"event_type": "crossing", "class_name": "car", "timestamp": 1.0}],
            )
        if "/v1/plates/1/crop" in url_str:
            return httpx.Response(
                200, content=b"\xff\xd8fakejpeg", headers={"content-type": "image/jpeg"}
            )
        if "/v1/plates/999/crop" in url_str:
            return httpx.Response(404, json={"detail": "not found"})
        if "/v1/plates" in url_str:
            # Check bounded limit enforcement
            limit_val = int(request.url.params.get("limit", 20))
            assert limit_val <= 20
            return httpx.Response(
                200, json=[{"id": 1, "plate_text": "1กข1234", "needs_review": False}]
            )
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    base_url = "http://testserver"

    # 1. api_get_ready
    ready = api_get_ready(client, base_url)
    assert ready is not None
    assert ready["active_job_id"] == "job-abc"

    # 2. api_start_job
    ok_start, res_start = api_start_job(client, base_url, "video.mp4", "scene_01_cctv", True)
    assert ok_start is True
    assert isinstance(res_start, dict)
    assert res_start["id"] == "job-xyz"

    # 3. api_stop_job
    ok_stop, res_stop = api_stop_job(client, base_url, "job-abc")
    assert ok_stop is True
    assert isinstance(res_stop, dict)
    assert res_stop["status"] == "completed"

    # 4. api_fetch_events
    evts = api_fetch_events(client, base_url)
    assert len(evts) == 1
    assert evts[0]["class_name"] == "car"

    # 5. api_fetch_plates with limit clamping test
    pls = api_fetch_plates(client, base_url, limit=100)
    assert len(pls) == 1
    assert pls[0]["plate_text"] == "1กข1234"

    # 6. api_fetch_plate_crop_bytes (success & 404)
    crop_ok = api_fetch_plate_crop_bytes(client, base_url, 1)
    assert crop_ok == b"\xff\xd8fakejpeg"

    crop_none = api_fetch_plate_crop_bytes(client, base_url, 999)
    assert crop_none is None


def test_ui_module_has_no_heavy_ml_imports() -> None:
    """Verify that src/ui/app.py does not import heavy ML libraries directly.

    Enforces architecture decoupling: UI must communicate via HTTP REST (httpx),
    keeping the UI container lightweight without PyTorch/CUDA dependencies.
    """
    ui_path = Path("src/ui/app.py")
    assert ui_path.exists(), "src/ui/app.py must exist"

    tree = ast.parse(ui_path.read_text(encoding="utf-8"))
    forbidden_modules = {
        "torch",
        "ultralytics",
        "onnxruntime",
        "easyocr",
        "cv2",
        "src.pipeline.engine",
    }

    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_names.add(node.module.split(".")[0])

    intersect = imported_names.intersection(forbidden_modules)
    assert not intersect, f"src/ui/app.py contains forbidden heavy ML imports: {intersect}"


def test_get_http_client_singleton() -> None:
    """Verify that get_http_client returns the same cached instance across invocations."""
    c1 = get_http_client()
    c2 = get_http_client()
    assert c1 is c2, "get_http_client must return a cached singleton instance"


def test_apptest_backend_offline_shows_error() -> None:
    """Verify AppTest catches backend offline scenario and displays error message."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).parent.parent / "src" / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=5)

    assert len(at.error) >= 1
    assert "Cannot connect to Backend API" in at.error[0].value


def test_apptest_backend_online_renders_dashboard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AppTest renders dashboard components when backend is reachable."""
    from streamlit.testing.v1 import AppTest

    def mock_get(self: httpx.Client, url: Any, **kwargs: Any) -> httpx.Response:
        url_str = str(url)
        if "health/ready" in url_str:
            return httpx.Response(
                200, json={"status": "ready", "active_jobs": 0, "active_job_id": None}
            )
        if "events" in url_str:
            return httpx.Response(
                200,
                json=[
                    {
                        "event_type": "crossing",
                        "class_name": "car",
                        "timestamp": 10.0,
                        "speed_kmh": 45.0,
                    }
                ],
            )
        if "plates" in url_str and "crop" in url_str:
            return httpx.Response(
                200, content=b"\xff\xd8fakejpeg", headers={"content-type": "image/jpeg"}
            )
        if "plates" in url_str:
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 1,
                        "plate_text": "1กข1234",
                        "display_text": "1กข1234",
                        "confidence": 0.95,
                        "needs_review": False,
                        "province": "กรุงเทพมหานคร",
                        "timestamp": 10.0,
                        "track_id": 1,
                        "is_valid_format": True,
                    }
                ],
            )
        return httpx.Response(404, json={"detail": "not found"})

    monkeypatch.setattr(httpx.Client, "get", mock_get)

    app_path = Path(__file__).parent.parent / "src" / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=5)

    assert len(at.error) == 0, f"Unexpected errors: {[e.value for e in at.error]}"
    assert len(at.sidebar.selectbox) >= 1
    assert len(at.sidebar.toggle) >= 1
    assert len(at.button) >= 2  # Start Job, Stop Job


def test_apptest_user_interaction_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify user selection on sidebar controls modifies session state appropriately."""
    from streamlit.testing.v1 import AppTest

    def mock_get(self: httpx.Client, url: Any, **kwargs: Any) -> httpx.Response:
        url_str = str(url)
        if "health/ready" in url_str:
            return httpx.Response(
                200, json={"status": "ready", "active_jobs": 0, "active_job_id": None}
            )
        return httpx.Response(200, json=[])

    monkeypatch.setattr(httpx.Client, "get", mock_get)

    app_path = Path(__file__).parent.parent / "src" / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=5)

    # Change scene selectbox
    at.sidebar.selectbox[0].select("scene_02_gate").run()
    assert at.session_state["scene_id"] == "scene_02_gate"

    # Toggle privacy blur
    at.sidebar.toggle[0].set_value(False).run()
    assert at.session_state["privacy_mode"] is False


def test_preview_runner_headless_check() -> None:
    """Verify scripts/run_ui_preview.py --headless-check executes successfully."""
    from scripts.run_ui_preview import run_headless_check

    assert run_headless_check() == 0



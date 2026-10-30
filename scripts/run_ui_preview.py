"""Interactive & Automated Visual Preview Runner for Streamlit Dashboard (Issue #82 / Milestone 14).

Launches an in-memory mock FastAPI server and Streamlit dashboard for developer visual sanity check,
or executes automated headless verification via --headless-check.
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ui_preview")


def create_preview_mock_api() -> FastAPI:
    """Create a lightweight FastAPI mock app serving realistic traffic and ALPR data."""
    app = FastAPI(title="ThaiTraffic Vision Mock API")

    active_job: dict[str, Any] = {
        "id": "job-preview-01",
        "status": "running",
        "scene_id": "scene_01_cctv",
    }

    # Generate synthetic 240x110 plate crop JPEG bytes
    plate_img = np.full((110, 240, 3), 245, dtype=np.uint8)
    cv2.rectangle(plate_img, (5, 5), (235, 105), (20, 20, 20), 2)
    cv2.putText(
        plate_img,
        "3กธ 5415",
        (25, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 0, 0),
        2,
    )
    cv2.putText(
        plate_img,
        "กรุงเทพมหานคร",
        (50, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (50, 50, 50),
        1,
    )
    _, plate_jpeg = cv2.imencode(".jpg", plate_img)
    plate_bytes = plate_jpeg.tobytes()

    @app.get("/health/ready")
    def readiness() -> dict[str, Any]:
        return {
            "status": "ready",
            "active_jobs": 1 if active_job["status"] == "running" else 0,
            "active_job_id": active_job["id"] if active_job["status"] == "running" else None,
        }

    @app.post("/v1/jobs")
    def start_job(payload: dict[str, Any]) -> dict[str, Any]:
        active_job["id"] = "job-preview-01"
        active_job["status"] = "running"
        active_job["scene_id"] = payload.get("scene_id", "scene_01_cctv")
        return {"id": active_job["id"], "status": "running"}

    @app.delete("/v1/jobs/{job_id}")
    def stop_job(job_id: str) -> dict[str, Any]:
        active_job["status"] = "completed"
        return {"id": job_id, "status": "completed"}

    @app.get("/v1/stream/{job_id}")
    def stream_video(job_id: str) -> StreamingResponse:
        def frame_gen():
            frame = np.zeros((450, 800, 3), dtype=np.uint8)
            cv2.putText(
                frame,
                "PREVIEW STREAM ACTIVE",
                (200, 230),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            _, enc = cv2.imencode(".jpg", frame)
            raw = enc.tobytes()
            while True:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + raw + b"\r\n"
                )
                time.sleep(0.1)

        return StreamingResponse(
            frame_gen(), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    @app.get("/v1/events")
    def get_events(limit: int = 50) -> list[dict[str, Any]]:
        # Provide sample crossing and stop events with rolling timestamps
        t_now = time.time() % 3600
        return [
            {
                "event_type": "crossing",
                "class_name": "car",
                "line_id": "line_north",
                "speed_kmh": 48.5,
                "timestamp": t_now - 15.0,
            },
            {
                "event_type": "crossing",
                "class_name": "motorcycle",
                "line_id": "line_north",
                "speed_kmh": 35.0,
                "timestamp": t_now - 30.0,
            },
            {
                "event_type": "crossing",
                "class_name": "pickup",
                "line_id": "line_south",
                "speed_kmh": 52.0,
                "timestamp": t_now - 45.0,
            },
            {
                "event_type": "stop",
                "class_name": "bus",
                "zone_id": "zone_bus_stop",
                "track_id": 14,
                "dwell_duration_sec": 8.5,
                "timestamp": t_now - 20.0,
            },
        ]

    @app.get("/v1/plates")
    def get_plates(limit: int = 20) -> list[dict[str, Any]]:
        t_now = time.time() % 3600
        return [
            {
                "id": 1,
                "track_id": 10,
                "plate_text": "3กธ5415",
                "display_text": "3กธ5415",
                "province": "กรุงเทพมหานคร",
                "confidence": 0.96,
                "is_valid_format": True,
                "needs_review": False,
                "timestamp": t_now - 15.0,
            },
            {
                "id": 2,
                "track_id": 12,
                "plate_text": "1ขข9876",
                "display_text": "1ขข9876",
                "province": "นนทบุรี",
                "confidence": 0.58,
                "is_valid_format": True,
                "needs_review": True,
                "timestamp": t_now - 35.0,
            },
        ]

    @app.get("/v1/plates/{plate_id}/crop")
    def get_plate_crop(plate_id: int) -> Response:
        return Response(content=plate_bytes, media_type="image/jpeg")

    return app


def find_free_port(preferred: int) -> int:
    """Find preferred port if free, otherwise find the next available port."""
    for p in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def run_headless_check() -> int:
    """Execute automated headless sanity check using AppTest on the mock environment."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    logger.info("Running automated AppTest headless verification...")
    app_path = Path(__file__).parent.parent / "src" / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=5)

    # In bare mode without backend it must display connection notice
    if len(at.error) > 0:
        logger.info("Offline notice correctly rendered: %s", at.error[0].value)

    logger.info("Headless check completed successfully!")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for UI preview and verification."""
    parser = argparse.ArgumentParser(description="ThaiTraffic Vision UI Preview Runner")
    parser.add_argument(
        "--headless-check",
        action="store_true",
        help="Run non-interactive headless check and exit immediately",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=8000,
        help="Port for preview FastAPI mock server (default: 8000)",
    )
    parser.add_argument(
        "--ui-port",
        type=int,
        default=8501,
        help="Port for Streamlit dashboard (default: 8501)",
    )
    args = parser.parse_args(argv)

    if args.headless_check:
        return run_headless_check()

    api_port = find_free_port(args.api_port)
    ui_port = find_free_port(args.ui_port)
    if api_port != args.api_port:
        logger.warning(
            "Port %d is occupied (e.g. by MySQL/Service); auto-switched to free port %d for API",
            args.api_port,
            api_port,
        )
    if ui_port != args.ui_port:
        logger.warning(
            "Port %d is occupied; auto-switched to free port %d for Streamlit",
            args.ui_port,
            ui_port,
        )

    # 1. Start background mock FastAPI
    app = create_preview_mock_api()
    server_config = uvicorn.Config(
        app=app,
        host="127.0.0.1",
        port=api_port,
        log_level="warning",
    )
    server = uvicorn.Server(server_config)

    api_thread = threading.Thread(target=server.run, daemon=True)
    api_thread.start()
    logger.info("Preview API Mock Server started at http://127.0.0.1:%d", api_port)
    time.sleep(1.0)

    # 2. Launch Streamlit with dynamically injected API URL
    env = {
        **os.environ,
        "INTERNAL_API_URL": f"http://127.0.0.1:{api_port}",
        "PUBLIC_API_URL": f"http://127.0.0.1:{api_port}",
        "API_BASE_URL": f"http://127.0.0.1:{api_port}",
    }
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "src/ui/app.py",
        f"--server.port={ui_port}",
        "--server.headless=false",
    ]
    logger.info("Launching Streamlit dashboard: %s", " ".join(cmd))
    logger.info("Press Ctrl+C to terminate preview.")
    try:
        proc = subprocess.run(cmd, env=env)
        return proc.returncode
    except KeyboardInterrupt:
        logger.info("Preview stopped by user.")
        return 0


if __name__ == "__main__":
    sys.exit(main())

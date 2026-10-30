"""Tests for CI Smoke & Regression Gate (Issue #84 / W14-3)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from scripts.ci_eval_smoke import (
    create_synthetic_smoke_video,
    main,
    run_full_dev_eval,
    run_smoke_test,
)


def test_create_synthetic_smoke_video(tmp_path: Path) -> None:
    """Verify synthetic video generation creates valid MP4 frames."""
    vid_file = tmp_path / "test_synth.mp4"
    res_path = create_synthetic_smoke_video(
        vid_file, num_frames=5, width=640, height=360, fps=25.0
    )
    assert res_path.exists()
    assert res_path.stat().st_size > 0

    cap = cv2.VideoCapture(str(res_path))
    assert cap.isOpened()
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        assert frame.shape == (360, 640, 3)
        count += 1
    cap.release()
    assert count == 5


def test_run_smoke_test_execution() -> None:
    """Verify run_smoke_test completes with status=passed and produces crossing events."""
    res = run_smoke_test(num_frames=10, max_timeout_sec=30.0)
    assert res["mode"] == "smoke"
    assert res["status"] == "passed"
    assert res["num_frames"] == 10
    assert res["elapsed_sec"] < 30.0
    assert res["events_count"] >= 1
    assert res["error"] is None


def test_run_full_dev_eval_missing_weights(tmp_path: Path) -> None:
    """Verify full-dev evaluation gracefully reports error when weights are missing."""
    non_existent = str(tmp_path / "missing_v4.pt")
    res = run_full_dev_eval(weights_path=non_existent)
    assert res["mode"] == "full-dev"
    assert res["status"] == "failed"
    assert "not found" in res["error"]


def test_run_full_dev_eval_logic(tmp_path: Path) -> None:
    """Verify full-dev evaluation compares actual metrics against minimum targets."""
    dummy_weights = tmp_path / "dummy_v4.pt"
    dummy_weights.write_text("weights")

    # 1. Passing metrics
    report_pass = tmp_path / "report_pass.json"
    report_pass.write_text(
        json.dumps({
            "models/dummy_v4.pt": {
                "mapped_4class": {"mAP50": 0.48},
                "speed": {"fps": 55.0},
            }
        })
    )
    res_pass = run_full_dev_eval(
        weights_path=str(dummy_weights), eval_json_path=str(report_pass)
    )
    assert res_pass["status"] == "passed"
    assert res_pass["measured"]["mapped_mAP50"] == 0.48

    # 2. Failing metrics (mAP too low)
    report_fail = tmp_path / "report_fail.json"
    report_fail.write_text(
        json.dumps({
            "models/dummy_v4.pt": {
                "mapped_4class": {"mAP50": 0.32},
                "speed": {"fps": 55.0},
            }
        })
    )
    res_fail = run_full_dev_eval(
        weights_path=str(dummy_weights), eval_json_path=str(report_fail)
    )
    assert res_fail["status"] == "failed"
    assert "did not meet minimum targets" in res_fail["error"]


def test_main_cli_smoke_mode(tmp_path: Path) -> None:
    """Verify main CLI returns 0 on smoke mode execution and writes output JSON."""
    out_json = tmp_path / "ci_out.json"
    exit_code = main(["--mode", "smoke", "--num-frames", "8", "--output-json", str(out_json)])
    assert exit_code == 0
    assert out_json.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["status"] == "passed"
    assert payload["num_frames"] == 8

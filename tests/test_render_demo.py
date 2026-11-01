"""Unit tests and privacy verification for scripts/render_demo.py (Issue #91 / W15-5)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts.render_demo import (
    main,
    render_demo_video,
)


def test_render_demo_synthetic_enforces_privacy_blur(tmp_path: Path) -> None:
    """Verify synthetic demo rendering enforces privacy blur with >75% sharpness reduction."""
    out_video = tmp_path / "demo_synthetic.mp4"
    res = render_demo_video(output_path=out_video, max_frames=15, synthetic=True)

    assert Path(res["output_path"]).exists()
    assert Path(res["output_path"]).stat().st_size > 0
    assert res["status"] == "completed"
    assert res["synthetic"] is True
    assert res["privacy_mode"] is True
    assert res["frames_written"] >= 15
    assert res["mean_laplacian_before"] > 50.0
    assert res["blur_reduction_ratio"] < 0.25


def test_render_demo_missing_source_raises(tmp_path: Path) -> None:
    """Verify that specifying a non-existent real source file raises FileNotFoundError."""
    missing_file = tmp_path / "non_existent_video.mp4"
    with pytest.raises(FileNotFoundError, match="Demo source video not found"):
        render_demo_video(
            source_path=missing_file,
            output_path=tmp_path / "dummy.mp4",
            synthetic=False,
        )


def test_render_demo_cli_main(tmp_path: Path) -> None:
    """Verify CLI main entrypoint executes successfully in synthetic mode."""
    out_cli = tmp_path / "cli_demo.mp4"
    ret = main(["--synthetic", "--max-frames", "15", "--output", str(out_cli)])
    assert ret == 0
    assert out_cli.exists()
    assert out_cli.stat().st_size > 0


def test_git_repository_pdpa_and_secret_hygiene() -> None:
    """Verify no raw video, weights, sqlite databases, or secret credentials are in Git."""
    proc = subprocess.run(
        ["git", "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    tracked_files = [f.strip().replace("\\", "/") for f in proc.stdout.splitlines() if f.strip()]

    forbidden_extensions = (
        ".mp4",
        ".avi",
        ".mov",
        ".pt",
        ".onnx",
        ".engine",
        ".db",
        ".sqlite3",
    )
    for f in tracked_files:
        assert not f.lower().endswith(
            forbidden_extensions
        ), f"PDPA/Large File Violation: {f} is tracked in git!"
        assert not f.startswith(".env"), f"Credential Violation: {f} is tracked in git!"
        assert not f.startswith(
            ".dvc/config.local"
        ), f"DVC local credentials tracked in git: {f}"
        assert not (
            f.startswith("data/raw/") and not f.endswith(".gitkeep")
        ), f"Raw surveillance data must not be tracked in git: {f}"
        assert not (
            f.startswith("data/eval/plate_crops/") and not f.endswith(".gitkeep")
        ), f"Unanonymized plate crops must not be tracked in git: {f}"

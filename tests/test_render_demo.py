"""Unit tests and privacy verification for scripts/render_demo.py (Issue #91 / W15-5)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.render_demo import (
    compute_laplacian_sharpness,
    render_demo_video,
)


def create_synthetic_plate_video(
    path: Path,
    num_frames: int = 5,
    w: int = 640,
    h: int = 480,
) -> tuple[Path, tuple[int, int, int, int]]:
    """Generate a synthetic test video featuring a sharp high-frequency license plate box."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))

    # Vehicle body box: [150, 100, 450, 380]
    # Plate box inside vehicle bumper: [240, 280, 360, 340]
    px1, py1, px2, py2 = 240, 280, 360, 340

    for _ in range(num_frames):
        frame = np.full((h, w, 3), 40, dtype=np.uint8)  # dark background
        # Vehicle body (gray)
        cv2.rectangle(frame, (150, 100), (450, 380), (120, 120, 120), -1)
        # License plate base (pure white)
        cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 255, 255), -1)
        # High-frequency Thai plate text simulation (alternating black bars)
        for x in range(px1 + 10, px2 - 10, 8):
            cv2.rectangle(frame, (x, py1 + 8), (x + 4, py2 - 8), (0, 0, 0), -1)

        writer.write(frame)

    writer.release()
    return path, (px1, py1, px2, py2)


def test_render_demo_cli_privacy_guard(tmp_path: Path) -> None:
    """Verify that attempting to render demo without privacy blur raises ValueError."""
    dummy_vid = tmp_path / "dummy.mp4"
    dummy_vid.write_bytes(b"dummy")

    with pytest.raises(ValueError, match="PDPA Compliance Violation"):
        render_demo_video(
            scene="scene_01_cctv",
            source_path=dummy_vid,
            output_path=tmp_path / "unblurred.mp4",
            privacy_mode=False,
            allow_unblurred_test_only=False,
        )


def test_render_demo_execution_and_blur_reduction(tmp_path: Path) -> None:
    """Verify demo video creation and mathematical proof of >75% privacy blur reduction."""
    video_path, (px1, py1, px2, py2) = create_synthetic_plate_video(
        tmp_path / "raw_plate.mp4", num_frames=5
    )
    output_path = tmp_path / "runs" / "demo_privacy_out.mp4"

    # Read original unblurred frame to measure baseline high-frequency sharpness
    cap_orig = cv2.VideoCapture(str(video_path))
    ret_orig, frame_orig = cap_orig.read()
    cap_orig.release()
    assert ret_orig is True and frame_orig is not None

    sharp_plate_crop = frame_orig[py1:py2, px1:px2]
    orig_sharpness = compute_laplacian_sharpness(sharp_plate_crop)
    assert orig_sharpness > 100.0, f"Expected high-frequency sharp pattern, got {orig_sharpness}"

    # Mock detector returning the vehicle box around the plate
    # Vehicle box: [150, 100, 450, 380, 0.95, 0 (car)]
    mock_det_box = np.array([[150.0, 100.0, 450.0, 380.0, 0.95, 0.0]], dtype=np.float32)

    rendered_file = render_demo_video(
        scene="scene_02_gate",
        source_path=video_path,
        output_path=output_path,
        privacy_mode=True,
        max_frames=5,
        detector_fn=lambda frame: mock_det_box,
    )

    # 1. Output file verification
    assert rendered_file.exists()
    assert rendered_file.stat().st_size > 0

    # 2. Read back rendered video and check blurred plate crop sharpness
    cap_rend = cv2.VideoCapture(str(rendered_file))
    ret_rend, frame_rend = cap_rend.read()
    cap_rend.release()
    assert ret_rend is True and frame_rend is not None

    blurred_plate_crop = frame_rend[py1:py2, px1:px2]
    blurred_sharpness = compute_laplacian_sharpness(blurred_plate_crop)

    # Mathematical verification: Laplacian variance reduction ratio < 0.25 (>75% reduction)
    blur_reduction_ratio = blurred_sharpness / orig_sharpness
    assert blur_reduction_ratio < 0.25, (
        f"Privacy blur insufficient! Reduction ratio {blur_reduction_ratio:.4f} "
        f"(orig={orig_sharpness:.1f}, blurred={blurred_sharpness:.1f})"
    )

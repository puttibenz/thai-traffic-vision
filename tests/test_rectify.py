"""Comprehensive Unit & Geometric Parity Tests for Plate Rectification (Issue #36 / W08-4).

Tests:
- 4-point clockwise ordering across all permutations and rotation angles
- Convex quadrilateral validation (Convex vs Bowtie vs Collinear vs Sub-area)
- Perspective warping to standard 240x110 px with geometric fidelity
- 2-line horizontal band splitting with default and resized dimensions
- Variance of Laplacian sharpness computation and blur quality gate
- Multi-tier fallback mechanism in rectify_plate (Keypoints -> Contour -> BBox)
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from src.alpr.rectify import (
    RectifiedPlateResult,
    compute_sharpness,
    is_blur,
    is_valid_quad,
    order_points,
    rectify_plate,
    split_plate_bands,
    warp_plate,
)


class TestPointOrdering:
    """Tests for order_points function."""

    def test_order_points_standard_axis_aligned(self) -> None:
        """Test that axis-aligned rectangle corners are ordered as [TL, TR, BR, BL]."""
        tl = [20.0, 30.0]
        tr = [220.0, 30.0]
        br = [220.0, 110.0]
        bl = [20.0, 110.0]
        canonical = np.array([tl, tr, br, bl], dtype=np.float32)

        # Test all 24 permutations (4!)
        for perm in itertools.permutations(canonical):
            pts_perm = np.array(perm, dtype=np.float32)
            ordered = order_points(pts_perm)
            assert np.allclose(ordered[0], tl, atol=1e-3), f"Failed TL for perm {perm}"
            assert np.allclose(ordered[1], tr, atol=1e-3), f"Failed TR for perm {perm}"
            assert np.allclose(ordered[2], br, atol=1e-3), f"Failed BR for perm {perm}"
            assert np.allclose(ordered[3], bl, atol=1e-3), f"Failed BL for perm {perm}"

    def test_order_points_rotated_quadrilateral(self) -> None:
        """Test ordering when quadrilateral is rotated at various angles."""
        center = np.array([150.0, 150.0])
        w, h = 120.0, 50.0
        base_corners = np.array(
            [
                [-w / 2, -h / 2],  # TL
                [w / 2, -h / 2],  # TR
                [w / 2, h / 2],  # BR
                [-w / 2, h / 2],  # BL
            ]
        )

        for angle_deg in [10.0, 20.0, -15.0, -30.0, 35.0, -40.0, 40.0, -45.0, 45.0]:
            rad = np.radians(angle_deg)
            cos_a, sin_a = np.cos(rad), np.sin(rad)
            rot_mat = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
            rotated = (base_corners @ rot_mat.T) + center

            ordered = order_points(rotated)
            # The ordered points should maintain clockwise relationship
            v_top = ordered[1] - ordered[0]
            v_bottom = ordered[2] - ordered[3]
            v_left = ordered[3] - ordered[0]

            assert v_top[0] > 0, f"Top edge must point right for angle {angle_deg}"
            assert v_bottom[0] > 0, f"Bottom edge must point right for angle {angle_deg}"
            assert v_left[1] > 0, f"Left edge must point down for angle {angle_deg}"

            # Verify aspect ratio: top width must be >= left height for rectangular plates
            len_top = np.linalg.norm(v_top)
            len_left = np.linalg.norm(v_left)
            assert (
                len_top >= len_left * 0.95
            ), f"Width ({len_top:.1f}) should be >= Height ({len_left:.1f}) for angle {angle_deg}"


class TestQuadValidation:
    """Tests for is_valid_quad function."""

    def test_valid_convex_quad(self) -> None:
        quad = np.array([[10, 10], [100, 12], [95, 60], [15, 55]], dtype=np.float32)
        assert is_valid_quad(quad, min_area=50.0) is True

    def test_degenerate_zero_area(self) -> None:
        quad = np.array([[10, 10], [10, 10], [10, 10], [10, 10]], dtype=np.float32)
        assert is_valid_quad(quad) is False

    def test_collinear_points(self) -> None:
        quad = np.array([[10, 10], [20, 20], [30, 30], [40, 40]], dtype=np.float32)
        assert is_valid_quad(quad) is False

    def test_self_intersecting_bowtie(self) -> None:
        # Cross shape / Bowtie quad
        quad = np.array([[10, 10], [100, 60], [100, 10], [10, 60]], dtype=np.float32)
        assert is_valid_quad(quad) is False


class TestPerspectiveWarping:
    """Tests for warp_plate function."""

    def test_warp_plate_shape_and_dtype(self) -> None:
        img = np.zeros((300, 400, 3), dtype=np.uint8)
        pts = np.array([[50, 40], [250, 60], [240, 150], [40, 130]], dtype=np.float32)

        warped = warp_plate(img, pts, target_size=(240, 110))
        assert warped.shape == (110, 240, 3)
        assert warped.dtype == np.uint8

    def test_warp_plate_reconstructs_colors(self) -> None:
        """Test perspective warping faithfully restores colored quadrants."""
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        # Quadrant 1 (top-left): Red (BGR 0, 0, 255)
        # Quadrant 2 (top-right): Green (BGR 0, 255, 0)
        # Quadrant 3 (bottom-right): Blue (BGR 255, 0, 0)
        # Quadrant 4 (bottom-left): Yellow (BGR 0, 255, 255)
        img[20:70, 20:70] = [0, 0, 255]
        img[20:70, 70:120] = [0, 255, 0]
        img[70:120, 70:120] = [255, 0, 0]
        img[70:120, 20:70] = [0, 255, 255]

        corners = np.array([[20, 20], [120, 20], [120, 120], [20, 120]], dtype=np.float32)
        warped = warp_plate(img, corners, target_size=(100, 100))

        # Check interior pixels of each quadrant
        assert np.allclose(warped[25, 25], [0, 0, 255], atol=10)
        assert np.allclose(warped[25, 75], [0, 255, 0], atol=10)
        assert np.allclose(warped[75, 75], [255, 0, 0], atol=10)
        assert np.allclose(warped[75, 25], [0, 255, 255], atol=10)


class TestBandSplitting:
    """Tests for split_plate_bands function."""

    def test_default_split_dimensions(self) -> None:
        plate = np.zeros((110, 240, 3), dtype=np.uint8)
        top, bottom = split_plate_bands(plate)

        # Top: 0% to 65% of 110 -> 72 px height, 240 px width
        assert top.shape == (72, 240, 3)
        # Bottom: 62% to 100% of 110 -> round(110*0.62)=68 to 110 -> 42 px height, 240 px width
        assert bottom.shape == (42, 240, 3)

    def test_split_with_target_resizing(self) -> None:
        plate = np.zeros((110, 240, 3), dtype=np.uint8)
        top, bottom = split_plate_bands(
            plate,
            top_size=(160, 48),
            bottom_size=(160, 32),
        )
        assert top.shape == (48, 160, 3)
        assert bottom.shape == (32, 160, 3)

    def test_split_preserves_content_order(self) -> None:
        """Top half has white, bottom half has black."""
        plate = np.zeros((100, 200, 3), dtype=np.uint8)
        plate[:50, :] = 255  # Top is white

        top, bottom = split_plate_bands(plate, top_ratio=(0.0, 0.4), bottom_ratio=(0.6, 1.0))
        assert np.mean(top) > 250.0, "Top band should be white"
        assert np.mean(bottom) < 5.0, "Bottom band should be black"

    def test_split_with_horizontal_inner_margin(self) -> None:
        """Test inner margin cropping to strip plate border."""
        plate = np.zeros((110, 240, 3), dtype=np.uint8)
        top, bottom = split_plate_bands(plate, horizontal_margin_ratio=0.04)
        assert top.shape == (72, 220, 3)
        assert bottom.shape == (42, 220, 3)


class TestSharpnessAndBlurQualityGate:
    """Tests for compute_sharpness and is_blur functions."""

    def test_sharp_vs_blurred_image(self) -> None:
        # Create sharp checkerboard pattern
        sharp = np.zeros((100, 200), dtype=np.uint8)
        sharp[::10, :] = 255
        sharp[:, ::10] = 255

        # Create heavily blurred version
        blurred = cv2.GaussianBlur(sharp, (21, 21), 8.0)

        sharp_score = compute_sharpness(sharp)
        blur_score = compute_sharpness(blurred)

        assert sharp_score > 500.0, f"Sharp score too low: {sharp_score}"
        assert blur_score < 50.0, f"Blur score too high: {blur_score}"
        assert is_blur(sharp, threshold=100.0) is False
        assert is_blur(blurred, threshold=100.0) is True

    def test_empty_image_sharpness(self) -> None:
        empty = np.zeros((0, 0), dtype=np.uint8)
        assert compute_sharpness(empty) == 0.0
        assert is_blur(empty) is True


class TestRectifyPlateOrchestration:
    """Tests for high-level rectify_plate function and fallbacks."""

    def test_primary_keypoints_method(self) -> None:
        img = np.full((200, 300, 3), 128, dtype=np.uint8)
        # Valid keypoints with confidence 0.95
        kpts = np.array(
            [
                [50.0, 60.0, 0.95],
                [200.0, 60.0, 0.95],
                [200.0, 140.0, 0.95],
                [50.0, 140.0, 0.95],
            ],
            dtype=np.float32,
        )
        res = rectify_plate(img, keypoints=kpts, target_size=(240, 110))

        assert isinstance(res, RectifiedPlateResult)
        assert res.method == "keypoints"
        assert res.rectified_image.shape == (110, 240, 3)
        assert res.top_band.shape[1] == 240
        assert res.bottom_band.shape[1] == 240
        assert len(res.ordered_corners) == 4

    def test_fallback_tier1_contour(self) -> None:
        """When keypoints are below confidence threshold, detect rectangle via contour."""
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        # Draw a bright high-contrast rectangular plate
        cv2.rectangle(img, (60, 50), (220, 120), (255, 255, 255), -1)

        # Low-confidence keypoints (e.g. 0.2 < threshold 0.5)
        bad_kpts = np.array([[0, 0, 0.2], [0, 0, 0.2], [0, 0, 0.2], [0, 0, 0.2]], dtype=np.float32)
        bbox = np.array([40, 30, 240, 140], dtype=np.float32)

        res = rectify_plate(img, keypoints=bad_kpts, bbox=bbox, target_size=(240, 110))
        assert res.method == "contour_fallback"
        assert res.rectified_image.shape == (110, 240, 3)

    def test_fallback_tier2_bbox(self) -> None:
        """When keypoints and contours are missing, fallback to axis-aligned bbox."""
        # Flat gray image with no contours
        img = np.full((200, 300, 3), 128, dtype=np.uint8)
        bbox = np.array([50, 40, 250, 130], dtype=np.float32)

        res = rectify_plate(img, keypoints=None, bbox=bbox, target_size=(240, 110))
        assert res.method == "bbox_fallback"
        assert res.rectified_image.shape == (110, 240, 3)
        assert np.allclose(res.ordered_corners[0], [50, 40])
        assert np.allclose(res.ordered_corners[1], [250, 40])
        assert np.allclose(res.ordered_corners[2], [250, 130])
        assert np.allclose(res.ordered_corners[3], [50, 130])

"""Unit and geometric parity tests for Scene Analytics (Issue #30 / W07-5).

Tests:
- LineCounter: Segment intersection, cross product direction, hysteresis deadband, anti-double count
- ZoneMonitor: Point-in-Polygon, dwell time accumulation, stationary vehicle condition, grace period
- SpeedEstimator: Homography projection accuracy, synthetic trapezoid parity, jitter smoothing
"""

from __future__ import annotations

import cv2
import numpy as np

from src.analytics.line_counter import (
    LineCounter,
    bbox_bottom_center,
    cross_product_2d,
    segments_intersect,
)
from src.analytics.speed import (
    SpeedEstimator,
    compute_homography_matrix,
    project_points_to_world,
)
from src.analytics.zones import ZoneMonitor, point_in_polygon


class MockTrack:
    """Mock Track object for analytics testing."""

    def __init__(self, track_id: int, bbox_xyxy: list[float], class_id: int = 0) -> None:
        self.track_id = track_id
        self.bbox_xyxy = np.array(bbox_xyxy, dtype=np.float32)
        self.class_id = class_id

    def to_xyxy(self) -> np.ndarray:
        return self.bbox_xyxy


# ---------------------------------------------------------------------------
# 1. LineCounter & Geometry Tests
# ---------------------------------------------------------------------------


def test_bbox_bottom_center() -> None:
    bbox = [100.0, 200.0, 300.0, 400.0]
    cx, cy = bbox_bottom_center(bbox)
    assert cx == 200.0
    assert cy == 400.0


def test_cross_product_2d() -> None:
    # Vector OA=(1, 0), OB=(0, 1) -> cross = 1*1 - 0*0 = 1 > 0 (counter-clockwise / left)
    cross = cross_product_2d(0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    assert cross > 0
    # Reversed OB=(0, -1) -> cross = -1 < 0
    cross_rev = cross_product_2d(0.0, 0.0, 1.0, 0.0, 0.0, -1.0)
    assert cross_rev < 0


def test_segments_intersect() -> None:
    # Perpendicular intersection
    assert segments_intersect((0, 5), (10, 5), (5, 0), (5, 10))
    # Parallel non-intersecting
    assert not segments_intersect((0, 0), (10, 0), (0, 2), (10, 2))
    # Collinear non-overlapping
    assert not segments_intersect((0, 0), (5, 0), (6, 0), (10, 0))
    # Touch at endpoint
    assert segments_intersect((0, 0), (5, 5), (5, 5), (10, 5))


def test_line_counter_single_crossing_and_direction() -> None:
    lines = [
        {
            "line_id": "line1",
            "p1": [0.0, 100.0],
            "p2": [200.0, 100.0],
            "hysteresis_px": 5.0,
        }
    ]
    counter = LineCounter(lines)

    # Frame 1: Vehicle above line at (100, 80)
    t1 = MockTrack(1, [80, 60, 120, 80], class_id=0)  # anchor = (100, 80)
    events1 = counter.update([t1], frame_idx=1)
    assert len(events1) == 0

    # Frame 2: Vehicle crosses line to (100, 120)
    t2 = MockTrack(1, [80, 100, 120, 120], class_id=0)  # anchor = (100, 120)
    events2 = counter.update([t2], frame_idx=2)
    assert len(events2) == 1
    assert events2[0].line_id == "line1"
    assert events2[0].track_id == 1
    assert events2[0].direction == "inbound"

    # Frame 3: Vehicle continues down (100, 140) -> Should NOT count again
    t3 = MockTrack(1, [80, 120, 120, 140], class_id=0)
    events3 = counter.update([t3], frame_idx=3)
    assert len(events3) == 0

    counts = counter.get_counts()
    assert counts["line1"]["inbound"]["car"] == 1


def test_line_counter_anti_jitter_double_counting() -> None:
    lines = [
        {
            "line_id": "line1",
            "p1": [0.0, 100.0],
            "p2": [200.0, 100.0],
            "hysteresis_px": 8.0,
        }
    ]
    counter = LineCounter(lines)

    # Cross down
    counter.update([MockTrack(1, [90, 80, 110, 95])], frame_idx=1)
    events = counter.update([MockTrack(1, [90, 90, 110, 105])], frame_idx=2)
    assert len(events) == 1

    # Jitter back and forth right at the line for 5 frames
    for f in range(3, 8):
        y = 100.0 + (1.0 if f % 2 == 0 else -1.0)
        ev = counter.update([MockTrack(1, [90, y - 10, 110, y])], frame_idx=f)
        assert len(ev) == 0, f"Double counted on frame {f}"

    counts = counter.get_counts()
    assert counts["line1"]["inbound"]["car"] == 1


# ---------------------------------------------------------------------------
# 2. ZoneMonitor Tests
# ---------------------------------------------------------------------------


def test_point_in_polygon() -> None:
    poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
    assert point_in_polygon((50, 50), poly)
    assert point_in_polygon((0, 0), poly)  # Boundary
    assert not point_in_polygon((150, 50), poly)


def test_zone_monitor_dwell_and_alert() -> None:
    zones = [
        {
            "zone_id": "bus_stop",
            "polygon": [[0, 0], [200, 0], [200, 200], [0, 200]],
            "max_dwell_sec": 0.5,  # 5 frames at 10 fps
            "max_speed_px_s": 20.0,
            "grace_frames": 2,
        }
    ]
    monitor = ZoneMonitor(zones)

    # Frame 1 to 4: Vehicle stationary at (100, 100)
    for f in range(1, 5):
        alerts = monitor.update(
            [MockTrack(1, [90, 90, 110, 100], class_id=4)], frame_idx=f, fps=10.0
        )
        assert len(alerts) == 0

    # Frame 5: Reaches 0.5 sec -> Alert triggers
    alerts5 = monitor.update([MockTrack(1, [90, 90, 110, 100], class_id=4)], frame_idx=5, fps=10.0)
    assert len(alerts5) == 1
    assert alerts5[0].zone_id == "bus_stop"
    assert alerts5[0].track_id == 1
    assert alerts5[0].class_id == 4

    # Frame 6: Still in zone -> Should not trigger duplicate alert
    alerts6 = monitor.update([MockTrack(1, [90, 90, 110, 100], class_id=4)], frame_idx=6, fps=10.0)
    assert len(alerts6) == 0


def test_zone_monitor_grace_period() -> None:
    zones = [
        {
            "zone_id": "red_zone",
            "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
            "max_dwell_sec": 0.4,  # 4 frames at 10 fps
            "grace_frames": 2,
        }
    ]
    monitor = ZoneMonitor(zones)

    # In zone for 2 frames
    monitor.update([MockTrack(1, [40, 40, 60, 50])], frame_idx=1, fps=10.0)
    monitor.update([MockTrack(1, [40, 40, 60, 50])], frame_idx=2, fps=10.0)

    # Temporarily flickers out for 1 frame (within grace period of 2)
    monitor.update([MockTrack(1, [140, 140, 160, 150])], frame_idx=3, fps=10.0)

    # Comes back in zone on frame 4 and 5
    monitor.update([MockTrack(1, [40, 40, 60, 50])], frame_idx=4, fps=10.0)
    alerts = monitor.update([MockTrack(1, [40, 40, 60, 50])], frame_idx=5, fps=10.0)
    # Should maintain accumulated history and alert
    assert len(alerts) == 1


# ---------------------------------------------------------------------------
# 3. SpeedEstimator & Homography Tests
# ---------------------------------------------------------------------------


def test_homography_projection_exact() -> None:
    # Define a trapezoid in image and a 10m x 20m rectangle in world coordinates
    img_pts = [[200.0, 100.0], [400.0, 100.0], [500.0, 500.0], [100.0, 500.0]]
    wld_pts = [[0.0, 0.0], [10.0, 0.0], [10.0, 20.0], [0.0, 20.0]]

    H = compute_homography_matrix(img_pts, wld_pts)
    proj = project_points_to_world(img_pts, H)

    assert np.allclose(proj, wld_pts, atol=1e-3)


def test_synthetic_constant_speed_estimation() -> None:
    # 10m width, 30m length road plane
    img_pts = [[300.0, 200.0], [700.0, 200.0], [900.0, 800.0], [100.0, 800.0]]
    wld_pts = [[0.0, 0.0], [10.0, 0.0], [10.0, 30.0], [0.0, 30.0]]

    fps = 30.0
    # Vehicle drives at 60 km/h = 16.6667 m/s -> dy_per_frame = 16.6667 / 30 = 0.5555 m
    estimator = SpeedEstimator(
        img_pts,
        wld_pts,
        fps=fps,
        window_frames=5,
        median_window=5,
        ema_alpha=0.5,
    )

    # Invert H to synthesize image points from world points
    H_inv = np.linalg.inv(estimator.H)

    speeds = []
    for f in range(1, 25):
        w_y = (f - 1) * (16.66667 / fps)
        w_pt = np.array([[[5.0, w_y]]], dtype=np.float64)
        i_pt = cv2.perspectiveTransform(w_pt, H_inv)[0, 0]

        # Bottom-center is i_pt
        bbox = [i_pt[0] - 20, i_pt[1] - 40, i_pt[0] + 20, i_pt[1]]
        trk = MockTrack(1, bbox)
        spd_dict = estimator.update([trk], frame_idx=f)
        if f > 10:
            speeds.append(spd_dict.get(1, 0.0))

    avg_speed = np.mean(speeds)
    # Expected speed ~ 60 km/h (tolerance within 1.5 km/h)
    assert abs(avg_speed - 60.0) < 1.5, f"Expected ~60 km/h, got {avg_speed}"


def test_speed_smoothing_reduces_jitter() -> None:
    img_pts = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]
    wld_pts = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]

    estimator = SpeedEstimator(
        img_pts, wld_pts, fps=30.0, window_frames=3, median_window=5, ema_alpha=0.2
    )

    smoothed_speeds = []

    # Vehicle at ~30 km/h (8.33 m/s) with Gaussian noise
    np.random.seed(42)
    for f in range(1, 30):
        true_y = (f - 1) * (8.33 / 30.0)
        noise = np.random.normal(0.0, 0.1)  # 10cm noise
        w_y = true_y + noise
        bbox = [45, (w_y * 10) - 10, 55, w_y * 10]
        trk = MockTrack(1, bbox)
        spd = estimator.update([trk], frame_idx=f)
        if f > 8:
            smoothed_speeds.append(spd.get(1, 0.0))

    # Standard deviation of smoothed speed should be stable
    assert np.std(smoothed_speeds) < 6.0

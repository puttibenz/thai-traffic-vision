"""Homography-based vehicle speed estimator (Issue #29 / W07-4).

Computes:
- 4-point Planar Homography matrix H using cv2.findHomography
- Pixel-to-World (meters) coordinate projection using cv2.perspectiveTransform
- Windowed distance displacement and speed estimation (km/h)
- Temporal smoothing via Moving Median and Exponential Moving Average (EMA)
- Physical speed bounding and outlier clamping
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from src.analytics.line_counter import bbox_bottom_center
from src.tracking.sort import Track


def compute_homography_matrix(
    image_points: np.ndarray | list[list[float]],
    world_points: np.ndarray | list[list[float]],
) -> np.ndarray:
    """Compute 3x3 planar homography transformation matrix from image to world plane."""
    img_pts = np.asarray(image_points, dtype=np.float32).reshape((4, 2))
    wld_pts = np.asarray(world_points, dtype=np.float32).reshape((4, 2))

    H, status = cv2.findHomography(img_pts, wld_pts, cv2.RANSAC)
    if H is None or np.isnan(H).any() or np.isinf(H).any():
        # Fallback to standard least squares if RANSAC fails on 4 points
        H, _ = cv2.findHomography(img_pts, wld_pts, 0)

    if H is None:
        raise ValueError("Failed to compute valid homography matrix from given points")

    det = np.linalg.det(H)
    if abs(det) < 1e-12:
        raise ValueError(f"Singular homography matrix computed (det={det})")

    return H.astype(np.float64)


def project_points_to_world(
    points_xy: np.ndarray | list[tuple[float, float]], H: np.ndarray
) -> np.ndarray:
    """Project image coordinates (N, 2) to world coordinates (N, 2) in meters."""
    pts = np.asarray(points_xy, dtype=np.float32).reshape((-1, 1, 2))
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    wld = cv2.perspectiveTransform(pts, H.astype(np.float64))
    return wld.reshape((-1, 2)).astype(np.float64)


@dataclass
class _TrackSpeedState:
    """Internal state for tracking vehicle trajectory in world coordinates."""

    history: deque[tuple[int, float, float]]  # (frame_idx, world_x, world_y)
    speed_median_queue: deque[float]
    last_ema_speed: float | None = None


class SpeedEstimator:
    """Estimates and smooths vehicle speeds using Planar Homography."""

    def __init__(
        self,
        image_points: np.ndarray | list[list[float]],
        world_points: np.ndarray | list[list[float]],
        fps: float = 30.0,
        window_frames: int = 5,
        median_window: int = 5,
        ema_alpha: float = 0.3,
        min_speed_kmh: float = 0.0,
        max_speed_kmh: float = 160.0,
        stationary_thr_m: float = 0.10,
    ) -> None:
        self.fps = float(max(fps, 1.0))
        self.window_frames = int(max(window_frames, 1))
        self.median_window = int(max(median_window, 1))
        self.ema_alpha = float(np.clip(ema_alpha, 0.01, 1.0))
        self.min_speed_kmh = float(min_speed_kmh)
        self.max_speed_kmh = float(max_speed_kmh)
        self.stationary_thr_m = float(stationary_thr_m)

        self.H = compute_homography_matrix(image_points, world_points)
        self.track_states: dict[int, _TrackSpeedState] = {}

    def reset(self) -> None:
        """Reset internal speed tracking states."""
        self.track_states.clear()

    def update(
        self,
        tracks: list[Track],
        frame_idx: int,
    ) -> dict[int, float]:
        """Update speeds for tracks in current frame; return dict of track_id -> speed_kmh."""
        current_speeds: dict[int, float] = {}
        if not tracks:
            return current_speeds

        anchors = [bbox_bottom_center(trk.to_xyxy()) for trk in tracks]
        world_pts = project_points_to_world(anchors, self.H)

        active_ids = set()

        for trk, wld in zip(tracks, world_pts):
            tid = trk.track_id
            active_ids.add(tid)
            wx, wy = float(wld[0]), float(wld[1])

            if tid not in self.track_states:
                self.track_states[tid] = _TrackSpeedState(
                    history=deque(maxlen=self.window_frames * 4),
                    speed_median_queue=deque(maxlen=self.median_window),
                    last_ema_speed=None,
                )

            st = self.track_states[tid]
            st.history.append((frame_idx, wx, wy))

            # Need at least window_frames history to estimate speed reliably
            if len(st.history) <= self.window_frames:
                current_speeds[tid] = 0.0
                continue

            # Compare against position window_frames back
            past_f, past_x, past_y = st.history[-self.window_frames - 1]
            delta_f = frame_idx - past_f
            if delta_f <= 0:
                continue

            delta_t = delta_f / self.fps
            delta_dist_m = float(np.hypot(wx - past_x, wy - past_y))

            # Threshold for stationary vehicle to prevent jitter crawling
            if delta_dist_m < self.stationary_thr_m:
                raw_kmh = 0.0
            else:
                raw_kmh = (delta_dist_m / delta_t) * 3.6

            # Outlier clamping
            raw_kmh = float(np.clip(raw_kmh, self.min_speed_kmh, self.max_speed_kmh))

            # Step 1: Median Filtering
            st.speed_median_queue.append(raw_kmh)
            median_kmh = float(np.median(list(st.speed_median_queue)))

            # Step 2: Exponential Moving Average (EMA)
            if st.last_ema_speed is None:
                ema_kmh = median_kmh
            else:
                ema_kmh = (self.ema_alpha * median_kmh) + (
                    (1.0 - self.ema_alpha) * st.last_ema_speed
                )

            st.last_ema_speed = ema_kmh
            current_speeds[tid] = float(np.round(ema_kmh, 1))

        # Cleanup tracks no longer active
        if frame_idx % 60 == 0:
            for tid in list(self.track_states.keys()):
                if tid not in active_ids and len(self.track_states[tid].history) > 30:
                    del self.track_states[tid]

        return current_speeds

"""Unit tests for 8-state Linear Kalman Filter (Issue #16 / W05-1)."""

from __future__ import annotations

import numpy as np
import pytest

from src.tracking.kalman import KalmanBoxFilter, xyah_to_xyxy, xyxy_to_xyah


class TestCoordinateConversions:
    def test_round_trip_1d(self):
        box_xyxy = np.array([100.0, 150.0, 300.0, 450.0], dtype=np.float32)
        xyah = xyxy_to_xyah(box_xyxy)
        recovered_xyxy = xyah_to_xyxy(xyah)
        assert np.allclose(box_xyxy, recovered_xyxy, atol=1e-4)

    def test_round_trip_2d(self):
        boxes_xyxy = np.array(
            [
                [10.0, 20.0, 110.0, 120.0],
                [50.0, 60.0, 200.0, 360.0],
                [0.0, 0.0, 50.0, 100.0],
            ],
            dtype=np.float32,
        )
        xyah = xyxy_to_xyah(boxes_xyxy)
        assert xyah.shape == (3, 4)
        recovered_xyxy = xyah_to_xyxy(xyah)
        assert np.allclose(boxes_xyxy, recovered_xyxy, atol=1e-4)

    def test_zero_height_guard(self):
        # Box with zero height x1=10, y1=20, x2=50, y2=20
        box_zero_h = np.array([10.0, 20.0, 50.0, 20.0], dtype=np.float32)
        xyah = xyxy_to_xyah(box_zero_h, eps=1e-4)
        assert not np.isnan(xyah).any()
        assert not np.isinf(xyah).any()
        assert xyah[3] == pytest.approx(1e-4)


class TestKalmanBoxFilter:
    def test_constant_velocity_tracking(self):
        """Simulate a vehicle moving with constant velocity: vx = 5 px/frame, vy = 2 px/frame."""
        initial_box = np.array([100.0, 200.0, 0.5, 100.0], dtype=np.float32)  # cx, cy, a, h
        kf = KalmanBoxFilter(initial_box)

        vx, vy = 5.0, 2.0
        curr_box = initial_box.copy()

        # Step 1: Update for 10 steps with constant velocity measurements
        for _ in range(10):
            curr_box[0] += vx
            curr_box[1] += vy
            kf.predict()
            kf.update(curr_box)

        # After learning velocity, state velocities should approximate true velocity
        assert kf.mean[4] == pytest.approx(vx, abs=0.5)
        assert kf.mean[5] == pytest.approx(vy, abs=0.5)

        # Step 2: Predict forward without measurement
        pred_box = kf.predict()
        expected_cx = curr_box[0] + vx
        expected_cy = curr_box[1] + vy
        assert pred_box[0] == pytest.approx(expected_cx, abs=1.0)
        assert pred_box[1] == pytest.approx(expected_cy, abs=1.0)

    def test_monotonic_covariance_growth_on_missing_observations(self):
        """When an object is not observed, state uncertainty must grow monotonically."""
        initial_box = np.array([200.0, 300.0, 1.2, 80.0], dtype=np.float32)
        kf = KalmanBoxFilter(initial_box)

        traces = []
        for _ in range(6):
            kf.predict()
            traces.append(float(np.trace(kf.covariance)))

        for i in range(len(traces) - 1):
            assert traces[i + 1] > traces[i], (
                "Covariance trace must strictly increase during missed detections"
            )

    def test_update_reduces_uncertainty(self):
        """When a measurement arrives, Kalman update must reduce state uncertainty."""
        initial_box = np.array([150.0, 150.0, 1.0, 50.0], dtype=np.float32)
        kf = KalmanBoxFilter(initial_box)

        # Predict several steps to let covariance blow up
        for _ in range(4):
            kf.predict()
        cov_prior = float(np.trace(kf.covariance))

        # Update with measurement
        kf.update(np.array([160.0, 160.0, 1.0, 50.0], dtype=np.float32))
        cov_posterior = float(np.trace(kf.covariance))

        assert cov_posterior < cov_prior, "Update step must decrease covariance uncertainty"

    def test_invalid_input_shapes_raise_error(self):
        with pytest.raises(ValueError):
            KalmanBoxFilter(np.array([1.0, 2.0, 3.0]))  # only 3 elements

        kf = KalmanBoxFilter(np.array([10.0, 10.0, 1.0, 20.0]))
        with pytest.raises(ValueError):
            kf.update(np.array([1.0, 2.0]))

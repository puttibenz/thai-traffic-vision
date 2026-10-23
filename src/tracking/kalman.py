"""8-State Linear Kalman Filter for Bounding Box Tracking (Issue #16 / W05-1).

Implements constant-velocity motion model in 2D image coordinates:
State vector: x = [cx, cy, a, h, v_cx, v_cy, v_a, v_h]^T
where:
- (cx, cy): center coordinates of bounding box
- a: aspect ratio (w / h)
- h: box height
- (v_cx, v_cy, v_a, v_h): respective linear velocities

Uses scale-adaptive noise covariance matrices based on DeepSORT/ByteTrack formulations.
"""

from __future__ import annotations

import numpy as np


def xyxy_to_xyah(boxes: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert bounding boxes from [x1, y1, x2, y2] to [cx, cy, a, h].

    Args:
        boxes: Array of shape (4,) or (N, 4) in [x1, y1, x2, y2] format.
        eps: Small epsilon to prevent zero height and division by zero.

    Returns:
        Array of the same shape in [cx, cy, a, h] format, where a = w / h.
    """
    is_1d = boxes.ndim == 1
    b = np.atleast_2d(boxes).astype(np.float32)

    x1 = b[:, 0]
    y1 = b[:, 1]
    x2 = b[:, 2]
    y2 = b[:, 3]

    w = np.maximum(eps, x2 - x1)
    h = np.maximum(eps, y2 - y1)
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    a = w / h

    xyah = np.stack([cx, cy, a, h], axis=-1)
    return xyah[0] if is_1d else xyah


def xyah_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert bounding boxes from [cx, cy, a, h] to [x1, y1, x2, y2].

    Args:
        boxes: Array of shape (4,) or (N, 4) in [cx, cy, a, h] format.

    Returns:
        Array of the same shape in [x1, y1, x2, y2] format.
    """
    is_1d = boxes.ndim == 1
    b = np.atleast_2d(boxes).astype(np.float32)

    cx = b[:, 0]
    cy = b[:, 1]
    a = b[:, 2]
    h = b[:, 3]

    w = a * h
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0

    xyxy = np.stack([x1, y1, x2, y2], axis=-1)
    return xyxy[0] if is_1d else xyxy


class KalmanBoxFilter:
    """8-state Linear Kalman Filter for bounding box tracking in image space.

    State:
        x = [cx, cy, a, h, v_cx, v_cy, v_a, v_h]^T
    Measurement:
        z = [cx, cy, a, h]^T
    """

    def __init__(self, bbox_xyah: np.ndarray) -> None:
        """Initialize filter with initial measurement [cx, cy, a, h].

        Args:
            bbox_xyah: Initial bounding box measurement [cx, cy, a, h].
        """
        measurement = np.asarray(bbox_xyah, dtype=np.float32).flatten()
        if len(measurement) != 4:
            raise ValueError(f"Expected measurement of shape (4,), got {measurement.shape}")

        # State transition matrix F (8x8)
        self.F = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        # Measurement matrix H (4x8)
        self.H = np.eye(4, 8, dtype=np.float32)

        # Scale weights according to ByteTrack/DeepSORT standards
        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

        # Initial state mean
        self.mean = np.zeros(8, dtype=np.float32)
        self.mean[:4] = measurement

        # Initial state covariance P (8x8)
        h = max(1e-4, float(measurement[3]))
        std_pos = [
            2.0 * self._std_weight_position * h,
            2.0 * self._std_weight_position * h,
            1e-2,
            2.0 * self._std_weight_position * h,
        ]
        std_vel = [
            10.0 * self._std_weight_velocity * h,
            10.0 * self._std_weight_velocity * h,
            1e-5,
            10.0 * self._std_weight_velocity * h,
        ]
        self.covariance = np.diag(np.square(np.array(std_pos + std_vel, dtype=np.float32)))

    def predict(self) -> np.ndarray:
        """Predict the state and covariance forward by one time step.

        Returns:
            Predicted bounding box in [cx, cy, a, h] format.
        """
        h = max(1e-4, float(self.mean[3]))

        # Safeguard: if predicted height is negative or zero, freeze velocity
        if self.mean[3] + self.mean[7] <= 0:
            self.mean[7] = 0.0

        # Process noise covariance Q (8x8)
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        Q = np.diag(np.square(np.array(std_pos + std_vel, dtype=np.float32)))

        # x = F * x
        self.mean = np.dot(self.F, self.mean)
        # P = F * P * F^T + Q
        self.covariance = np.linalg.multi_dot([self.F, self.covariance, self.F.T]) + Q

        return self.mean[:4].copy()

    def update(self, measurement_xyah: np.ndarray) -> np.ndarray:
        """Update state estimate with new measurement [cx, cy, a, h].

        Args:
            measurement_xyah: Array of shape (4,) [cx, cy, a, h].

        Returns:
            Updated state vector mean (8,).
        """
        z = np.asarray(measurement_xyah, dtype=np.float32).flatten()
        if len(z) != 4:
            raise ValueError(f"Expected measurement of shape (4,), got {z.shape}")

        h = max(1e-4, float(self.mean[3]))

        # Measurement noise covariance R (4x4)
        std_m = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        R = np.diag(np.square(np.array(std_m, dtype=np.float32)))

        # Innovation: y = z - H * x
        y = z - np.dot(self.H, self.mean)

        # Innovation covariance: S = H * P * H^T + R
        S = np.linalg.multi_dot([self.H, self.covariance, self.H.T]) + R

        # Kalman gain: K = P * H^T * S^-1
        # Solved via linear equation S^T * K^T = (P * H^T)^T for numerical stability
        PHt = np.dot(self.covariance, self.H.T)
        K = np.linalg.solve(S, PHt.T).T

        # Update mean: x = x + K * y
        self.mean = self.mean + np.dot(K, y)

        # Update covariance: P = (I - K * H) * P
        I_KH = np.eye(8, dtype=np.float32) - np.dot(K, self.H)
        updated_cov = np.dot(I_KH, self.covariance)

        # Enforce covariance symmetry in float32
        self.covariance = 0.5 * (updated_cov + updated_cov.T)

        return self.mean.copy()

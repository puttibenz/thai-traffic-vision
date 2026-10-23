"""SORT (Simple Online and Realtime Tracking) implementation (Issue #18 / W05-3).

Manages multi-object track lifecycle:
- Tentative: New track initialized from unmatched detection
- Confirmed: Promoted after consecutive hits >= min_hits
- Lost: Temporarily unobserved but predicted forward
- Removed: Pruned when time_since_update > max_age or unmatched while Tentative
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

import numpy as np

from src.tracking.association import associate_detections_to_trackers
from src.tracking.kalman import KalmanBoxFilter, xyah_to_xyxy, xyxy_to_xyah


class TrackState(StrEnum):
    TENTATIVE = "Tentative"
    CONFIRMED = "Confirmed"
    LOST = "Lost"
    REMOVED = "Removed"


class Track:
    """Individual vehicle track maintained across video frames."""

    _count: int = 0

    def __init__(
        self,
        bbox_xyxy: np.ndarray,
        score: float,
        class_id: int,
    ) -> None:
        Track._count += 1
        self.track_id: int = Track._count
        self.class_id: int = int(class_id)
        self.score: float = float(score)

        # Initialize Kalman Filter with [cx, cy, a, h]
        xyah = xyxy_to_xyah(bbox_xyxy)
        self.kf = KalmanBoxFilter(xyah)

        self.hits: int = 1
        self.age: int = 0
        self.time_since_update: int = 0
        self.state: TrackState = TrackState.TENTATIVE

    @classmethod
    def reset_counter(cls) -> None:
        """Reset global track ID counter (useful for reproducible tests/evaluations)."""
        cls._count = 0

    def predict(self) -> np.ndarray:
        """Advance state prediction and return bounding box in [x1, y1, x2, y2]."""
        pred_xyah = self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hits = 0
        self.time_since_update += 1

        pred_xyxy = xyah_to_xyxy(pred_xyah)
        return pred_xyxy

    def update(
        self,
        bbox_xyxy: np.ndarray,
        score: float,
        class_id: int,
        min_hits: int = 3,
    ) -> None:
        """Update track with newly matched detection."""
        xyah = xyxy_to_xyah(bbox_xyxy)
        self.kf.update(xyah)

        self.time_since_update = 0
        self.hits += 1
        self.score = float(score)
        self.class_id = int(class_id)

        if self.hits >= min_hits:
            self.state = TrackState.CONFIRMED
        elif self.state == TrackState.LOST:
            self.state = TrackState.CONFIRMED

    def mark_missed(self, max_age: int = 30) -> None:
        """Mark track as unobserved in the current frame."""
        # Tentative tracks that miss immediately are pruned (prevents ghost noise)
        if self.state == TrackState.TENTATIVE:
            self.state = TrackState.REMOVED
        elif self.time_since_update > max_age:
            self.state = TrackState.REMOVED
        else:
            self.state = TrackState.LOST

    def to_xyxy(self) -> np.ndarray:
        """Current estimated bounding box in [x1, y1, x2, y2]."""
        return xyah_to_xyxy(self.kf.mean[:4])

    def to_dict(self) -> dict[str, Any]:
        """Serialize track state for debugging and visualization."""
        box = self.to_xyxy().tolist()
        return {
            "track_id": self.track_id,
            "bbox": box,
            "score": self.score,
            "class_id": self.class_id,
            "state": self.state.value,
            "hits": self.hits,
            "age": self.age,
            "time_since_update": self.time_since_update,
        }


class SortTracker:
    """SORT multi-object tracker."""

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        class_aware: bool = True,
    ) -> None:
        """Initialize SORT tracker.

        Args:
            max_age: Maximum consecutive frames to keep alive an unobserved track.
            min_hits: Minimum hits required before promoting a track to Confirmed.
            iou_threshold: Minimum IoU required for bipartite association.
            class_aware: If True, tracks will only match detections of the same class.
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.class_aware = class_aware

        self.tracks: list[Track] = []
        self.frame_count: int = 0

    def reset(self) -> None:
        """Reset tracker state and track ID counter."""
        self.tracks.clear()
        self.frame_count = 0
        Track.reset_counter()

    def update(self, dets: np.ndarray) -> list[Track]:
        """Update tracker with detections from current video frame.

        Args:
            dets: Array of shape (N, 6) in [x1, y1, x2, y2, score, class_id] format,
                  or shape (0, 6) if no objects detected.

        Returns:
            List of confirmed active Tracks that were updated in the current frame.
        """
        self.frame_count += 1
        dets_arr = (
            np.asarray(dets, dtype=np.float32).reshape(-1, 6)
            if len(dets) > 0
            else np.zeros((0, 6), dtype=np.float32)
        )

        det_boxes = dets_arr[:, :4]
        det_scores = dets_arr[:, 4]
        det_classes = dets_arr[:, 5].astype(np.int64)

        # 1. Predict new locations of existing tracks
        predicted_boxes: list[np.ndarray] = []
        active_tracks: list[Track] = []

        for trk in self.tracks:
            pred_box = trk.predict()
            if not np.any(np.isnan(pred_box)) and not np.any(np.isinf(pred_box)):
                predicted_boxes.append(pred_box)
                active_tracks.append(trk)
            else:
                trk.state = TrackState.REMOVED

        self.tracks = active_tracks
        trk_boxes = (
            np.array(predicted_boxes, dtype=np.float32)
            if predicted_boxes
            else np.zeros((0, 4), dtype=np.float32)
        )
        trk_classes = (
            np.array([t.class_id for t in self.tracks], dtype=np.int64)
            if self.tracks
            else np.zeros((0,), dtype=np.int64)
        )

        # 2. Hungarian Data Association
        matches, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            det_boxes=det_boxes,
            trk_boxes=trk_boxes,
            iou_threshold=self.iou_threshold,
            det_classes=det_classes,
            trk_classes=trk_classes,
            class_aware=self.class_aware,
        )

        # 3. Update matched tracks
        for d_idx, t_idx in matches:
            self.tracks[t_idx].update(
                bbox_xyxy=det_boxes[d_idx],
                score=det_scores[d_idx],
                class_id=int(det_classes[d_idx]),
                min_hits=self.min_hits,
            )

        # 4. Mark unmatched tracks as missed
        for t_idx in unmatched_trks:
            self.tracks[t_idx].mark_missed(max_age=self.max_age)

        # 5. Create new tracks for unmatched detections
        for d_idx in unmatched_dets:
            new_trk = Track(
                bbox_xyxy=det_boxes[d_idx],
                score=det_scores[d_idx],
                class_id=int(det_classes[d_idx]),
            )
            if new_trk.hits >= self.min_hits:
                new_trk.state = TrackState.CONFIRMED
            elif self.frame_count <= self.min_hits:
                new_trk.state = TrackState.CONFIRMED
            self.tracks.append(new_trk)

        # 6. Filter out dead tracks
        self.tracks = [t for t in self.tracks if t.state != TrackState.REMOVED]

        # 7. Output confirmed tracks updated in the current frame
        output_tracks: list[Track] = []
        for trk in self.tracks:
            if trk.time_since_update == 0:
                if trk.state == TrackState.CONFIRMED or self.frame_count <= self.min_hits:
                    output_tracks.append(trk)

        return output_tracks

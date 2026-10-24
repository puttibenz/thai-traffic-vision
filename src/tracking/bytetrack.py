"""ByteTrack multi-object tracking implementation (Issue #21 / W06-1).

Implements Two-Stage Association:
- Stage 1: High-confidence detections matched with existing confirmed & lost tracks.
- Stage 2: Low-confidence detections matched with active tracks (recovering occluded vehicles).
- Stage 3: Remaining high-confidence detections matched with tentative tracks.
- Low-confidence detections never initiate new tracks, avoiding false positive ghost tracks.
"""

from __future__ import annotations

import numpy as np

from src.tracking.association import associate_detections_to_trackers
from src.tracking.sort import Track, TrackState


class ByteTracker:
    """ByteTrack multi-object tracker."""

    def __init__(
        self,
        high_thresh: float = 0.30,
        low_thresh: float = 0.15,
        new_track_thresh: float | None = None,
        match_thresh: float = 0.30,
        second_match_thresh: float = 0.50,
        unconfirmed_match_thresh: float = 0.30,
        max_age: int = 30,
        min_hits: int = 3,
        class_aware: bool = True,
        fuse_score: bool = True,
    ) -> None:
        """Initialize ByteTracker.

        Args:
            high_thresh: Confidence threshold for high-confidence detections (Stage 1).
            low_thresh: Confidence threshold for low-confidence detections (Stage 2).
            new_track_thresh: Minimum score to initialize a new track (defaults to high_thresh).
            match_thresh: IoU threshold for Stage 1 matching.
            second_match_thresh: IoU threshold for Stage 2 low-score recovery (default: 0.50).
            unconfirmed_match_thresh: IoU threshold for matching tentative tracks.
            max_age: Maximum consecutive frames to keep alive an unobserved track.
            min_hits: Minimum hits required before promoting a track to Confirmed.
            class_aware: If True, tracks will only match detections of the same class.
            fuse_score: If True, scales IoU by detection score in Stage 1 Hungarian cost.
        """
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.new_track_thresh = float(
            new_track_thresh if new_track_thresh is not None else high_thresh
        )
        self.match_thresh = float(match_thresh)
        self.second_match_thresh = float(second_match_thresh)
        self.unconfirmed_match_thresh = float(unconfirmed_match_thresh)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.class_aware = bool(class_aware)
        self.fuse_score = bool(fuse_score)

        self.tracks: list[Track] = []
        self.frame_count: int = 0

    def reset(self) -> None:
        """Reset tracker state and global track ID counter."""
        self.tracks.clear()
        self.frame_count = 0
        Track.reset_counter()

    def update(self, dets: np.ndarray) -> list[Track]:
        """Update tracker with detections from the current video frame.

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

        det_scores = dets_arr[:, 4] if len(dets_arr) > 0 else np.zeros((0,), dtype=np.float32)

        # 1. Split detections into high-confidence and low-confidence
        high_mask = det_scores >= self.high_thresh
        low_mask = (det_scores >= self.low_thresh) & (~high_mask)

        dets_high = dets_arr[high_mask]
        dets_low = dets_arr[low_mask]

        # 2. Predict new locations of all existing tracks
        active_tracks: list[Track] = []
        for trk in self.tracks:
            pred_box = trk.predict()
            if not np.any(np.isnan(pred_box)) and not np.any(np.isinf(pred_box)):
                active_tracks.append(trk)
            else:
                trk.state = TrackState.REMOVED

        self.tracks = active_tracks

        # Split tracks into confirmed/lost pool and unconfirmed/tentative pool
        tracked_pool: list[Track] = []
        unconfirmed_pool: list[Track] = []

        for trk in self.tracks:
            if trk.state in (TrackState.CONFIRMED, TrackState.LOST):
                tracked_pool.append(trk)
            elif trk.state == TrackState.TENTATIVE:
                unconfirmed_pool.append(trk)

        # Helper to extract box, score, class arrays
        def _get_trk_arrays(trks: list[Track]) -> tuple[np.ndarray, np.ndarray]:
            if not trks:
                return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
            b = np.array([t.to_xyxy() for t in trks], dtype=np.float32)
            c = np.array([t.class_id for t in trks], dtype=np.int64)
            return b, c

        # -------------------------------------------------------------
        # Step 3: First Association (Stage 1: Tracked Pool vs Dets High)
        # -------------------------------------------------------------
        d_high_boxes = (
            dets_high[:, :4] if len(dets_high) > 0 else np.zeros((0, 4), dtype=np.float32)
        )
        d_high_scores = dets_high[:, 4] if len(dets_high) > 0 else np.zeros((0,), dtype=np.float32)
        d_high_classes = (
            dets_high[:, 5].astype(np.int64)
            if len(dets_high) > 0
            else np.zeros((0,), dtype=np.int64)
        )

        t_pool_boxes, t_pool_classes = _get_trk_arrays(tracked_pool)

        matches_stage1, unmatched_d_high_idx, unmatched_t_pool_idx = (
            associate_detections_to_trackers(
                det_boxes=d_high_boxes,
                trk_boxes=t_pool_boxes,
                iou_threshold=self.match_thresh,
                det_classes=d_high_classes,
                trk_classes=t_pool_classes,
                class_aware=self.class_aware,
                det_scores=d_high_scores,
                fuse_score=self.fuse_score,
            )
        )

        # Update matched tracks in Stage 1
        for d_idx, t_idx in matches_stage1:
            tracked_pool[t_idx].update(
                bbox_xyxy=d_high_boxes[d_idx],
                score=d_high_scores[d_idx],
                class_id=int(d_high_classes[d_idx]),
                min_hits=self.min_hits,
            )

        # Remaining unmatched tracks from Stage 1
        rem_tracked_pool = [tracked_pool[i] for i in unmatched_t_pool_idx]

        # -------------------------------------------------------------
        # Step 4: Second Association (Stage 2: Low-Conf Recovery)
        # ByteTrack Paper Sec 3.2: ONLY active confirmed tracks participate
        # Lost tracks are kept in memory but excluded from low-score matching
        # -------------------------------------------------------------
        r_active_pool = [t for t in rem_tracked_pool if t.state == TrackState.CONFIRMED]
        r_lost_pool = [t for t in rem_tracked_pool if t.state == TrackState.LOST]

        d_low_boxes = dets_low[:, :4] if len(dets_low) > 0 else np.zeros((0, 4), dtype=np.float32)
        d_low_scores = dets_low[:, 4] if len(dets_low) > 0 else np.zeros((0,), dtype=np.float32)
        d_low_classes = (
            dets_low[:, 5].astype(np.int64) if len(dets_low) > 0 else np.zeros((0,), dtype=np.int64)
        )

        r_active_boxes, r_active_classes = _get_trk_arrays(r_active_pool)

        matches_stage2, _unmatched_d_low_idx, unmatched_r_active_idx = (
            associate_detections_to_trackers(
                det_boxes=d_low_boxes,
                trk_boxes=r_active_boxes,
                iou_threshold=self.second_match_thresh,
                det_classes=d_low_classes,
                trk_classes=r_active_classes,
                class_aware=self.class_aware,
                det_scores=d_low_scores,
                fuse_score=False,  # Pure geometric IoU in Stage 2
            )
        )

        # Update matched active tracks in Stage 2 (recovered tracks)
        for d_idx, t_idx in matches_stage2:
            r_active_pool[t_idx].update(
                bbox_xyxy=d_low_boxes[d_idx],
                score=d_low_scores[d_idx],
                class_id=int(d_low_classes[d_idx]),
                min_hits=self.min_hits,
            )

        # Mark unmatched active tracks as missed (transition to LOST)
        for t_idx in unmatched_r_active_idx:
            r_active_pool[t_idx].mark_missed(max_age=self.max_age)

        # Lost tracks that did not match in Stage 1 continue to age
        for lost_trk in r_lost_pool:
            lost_trk.mark_missed(max_age=self.max_age)

        # -------------------------------------------------------------
        # Step 5: Third Association (Stage 3: Tentative Pool vs Rem High)
        # -------------------------------------------------------------
        rem_d_high_boxes = (
            d_high_boxes[unmatched_d_high_idx]
            if len(unmatched_d_high_idx) > 0
            else np.zeros((0, 4), dtype=np.float32)
        )
        rem_d_high_scores = (
            d_high_scores[unmatched_d_high_idx]
            if len(unmatched_d_high_idx) > 0
            else np.zeros((0,), dtype=np.float32)
        )
        rem_d_high_classes = (
            d_high_classes[unmatched_d_high_idx]
            if len(unmatched_d_high_idx) > 0
            else np.zeros((0,), dtype=np.int64)
        )

        unconfirmed_boxes, unconfirmed_classes = _get_trk_arrays(unconfirmed_pool)

        matches_stage3, unmatched_rem_d_high_idx, unmatched_unconfirmed_idx = (
            associate_detections_to_trackers(
                det_boxes=rem_d_high_boxes,
                trk_boxes=unconfirmed_boxes,
                iou_threshold=self.unconfirmed_match_thresh,
                det_classes=rem_d_high_classes,
                trk_classes=unconfirmed_classes,
                class_aware=self.class_aware,
                det_scores=rem_d_high_scores,
                fuse_score=False,
            )
        )

        for d_idx, t_idx in matches_stage3:
            unconfirmed_pool[t_idx].update(
                bbox_xyxy=rem_d_high_boxes[d_idx],
                score=rem_d_high_scores[d_idx],
                class_id=int(rem_d_high_classes[d_idx]),
                min_hits=self.min_hits,
            )

        # Unmatched tentative tracks are discarded immediately (REMOVED)
        for t_idx in unmatched_unconfirmed_idx:
            unconfirmed_pool[t_idx].mark_missed(max_age=self.max_age)

        # -------------------------------------------------------------
        # Step 6: Initialize New Tracks from Remaining High Detections
        # -------------------------------------------------------------
        for d_idx in unmatched_rem_d_high_idx:
            score = float(rem_d_high_scores[d_idx])
            if score >= self.new_track_thresh:
                new_trk = Track(
                    bbox_xyxy=rem_d_high_boxes[d_idx],
                    score=score,
                    class_id=int(rem_d_high_classes[d_idx]),
                )
                if new_trk.hits >= self.min_hits or self.frame_count <= self.min_hits:
                    new_trk.state = TrackState.CONFIRMED
                self.tracks.append(new_trk)

        # -------------------------------------------------------------
        # Step 7: Filter Dead Tracks and Gather Active Outputs
        # -------------------------------------------------------------
        self.tracks = [t for t in self.tracks if t.state != TrackState.REMOVED]

        output_tracks: list[Track] = []
        for trk in self.tracks:
            if trk.time_since_update == 0:
                if trk.state == TrackState.CONFIRMED or self.frame_count <= self.min_hits:
                    output_tracks.append(trk)

        return output_tracks

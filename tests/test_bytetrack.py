"""Comprehensive unit and simulation tests for ByteTracker (Issue #22 / W06-2)."""

from __future__ import annotations

import numpy as np
import pytest

from src.tracking.bytetrack import ByteTracker
from src.tracking.sort import Track, TrackState


class TestByteTracker:
    def setup_method(self) -> None:
        Track.reset_counter()

    def test_low_confidence_occlusion_recovery(self) -> None:
        """Vehicle with score dropping to 0.15 is recovered in Stage 2 and retains same track_id."""
        tracker = ByteTracker(
            high_thresh=0.25,
            low_thresh=0.10,
            second_match_thresh=0.30,
            min_hits=1,
        )

        # Frame 1: High confidence detection -> Confirmed track
        det_f1 = np.array([[100.0, 100.0, 150.0, 150.0, 0.90, 0]], dtype=np.float32)
        out_f1 = tracker.update(det_f1)
        assert len(out_f1) == 1
        orig_id = out_f1[0].track_id
        assert out_f1[0].state == TrackState.CONFIRMED

        # Frame 2 to 4: Vehicle partially occluded, score drops to 0.18 (in [0.10, 0.25))
        # Kalman filter predicts movement: vehicle moves 5 pixels right per frame
        box = np.array([100.0, 100.0, 150.0, 150.0, 0.18, 0], dtype=np.float32)
        for _ in range(3):
            box[0] += 5.0
            box[2] += 5.0
            out = tracker.update(box[None, :])
            assert len(out) == 1, "Vehicle should be recovered in Stage 2"
            assert out[0].track_id == orig_id, "Track ID must remain continuous across occlusion"
            assert out[0].time_since_update == 0

    def test_low_score_noise_never_spawns_new_tracks(self) -> None:
        """Low-confidence detections (score < high_thresh) must not initiate a new track."""
        tracker = ByteTracker(high_thresh=0.25, low_thresh=0.10)

        # Single detection with score 0.15
        noise_det = np.array([[200.0, 200.0, 260.0, 260.0, 0.15, 0]], dtype=np.float32)
        out = tracker.update(noise_det)

        assert len(out) == 0
        assert len(tracker.tracks) == 0, "No tracks should be created from low-score noise"

    def test_tentative_tracks_do_not_match_low_score_detections(self) -> None:
        """Tentative tracks must NOT match low-confidence detections in Stage 2."""
        tracker = ByteTracker(
            high_thresh=0.25,
            low_thresh=0.10,
            min_hits=3,
        )
        tracker.frame_count = 10  # Past initial startup frames

        # Frame 1: High confidence detection initializes a Tentative track
        high_det = np.array([[50.0, 50.0, 100.0, 100.0, 0.85, 0]], dtype=np.float32)
        out1 = tracker.update(high_det)
        assert len(out1) == 0
        assert len(tracker.tracks) == 1
        assert tracker.tracks[0].state == TrackState.TENTATIVE

        # Frame 2: Only low-confidence detection (score 0.15) at the same position
        low_det = np.array([[51.0, 50.0, 101.0, 100.0, 0.15, 0]], dtype=np.float32)
        out2 = tracker.update(low_det)
        assert len(out2) == 0
        # Tentative track must be pruned as REMOVED (not matched to low_det)
        assert len(tracker.tracks) == 0

    def test_class_aware_two_stage_gating(self) -> None:
        """Low-confidence recovery in Stage 2 must respect class boundaries."""
        tracker = ByteTracker(
            high_thresh=0.25,
            low_thresh=0.10,
            class_aware=True,
            min_hits=1,
        )

        # Track 0: Car (class 0)
        det_car = np.array([[100.0, 100.0, 160.0, 160.0, 0.90, 0]], dtype=np.float32)
        out = tracker.update(det_car)
        assert len(out) == 1
        assert out[0].class_id == 0

        # Next frame: Low-confidence detection at identical box, but class is Motorcycle
        det_moto_low = np.array([[100.0, 100.0, 160.0, 160.0, 0.18, 1]], dtype=np.float32)
        out = tracker.update(det_moto_low)

        # Motorcycle should NOT match existing Car track; low score creates no new track
        assert len(out) == 0
        assert tracker.tracks[0].state == TrackState.LOST

    def test_score_fusion_tie_breaking(self) -> None:
        """In Stage 1, fuse_score=True prefers higher confidence detection over lower confidence."""
        tracker = ByteTracker(
            high_thresh=0.20,
            low_thresh=0.10,
            match_thresh=0.10,
            fuse_score=True,
            min_hits=1,
        )

        # Establish track at [100, 100, 150, 150]
        init_box = np.array([[100.0, 100.0, 150.0, 150.0, 0.90, 0]], dtype=np.float32)
        tracker.update(init_box)

        # Frame 2: Two candidate detections with equal geometric distance/overlap
        # Candidate A: score 0.25, offset 2px
        # Candidate B: score 0.95, offset 2px
        candidates = np.array(
            [
                [102.0, 100.0, 152.0, 150.0, 0.25, 0],
                [100.0, 102.0, 150.0, 152.0, 0.95, 0],
            ],
            dtype=np.float32,
        )

        out = tracker.update(candidates)
        # Ensure Track 1 matched Candidate B with score 0.95 (due to score-fused lower cost)
        trk1 = next(t for t in out if t.track_id == 1)
        assert trk1.score == pytest.approx(0.95, abs=1e-3)

    def test_empty_detections_and_reset_lifecycle(self) -> None:
        """Tracker properly ages out tracks on empty frames and cleanly resets."""
        tracker = ByteTracker(
            high_thresh=0.25,
            low_thresh=0.10,
            max_age=2,
            min_hits=1,
        )

        det = np.array([[10.0, 10.0, 50.0, 50.0, 0.85, 0]], dtype=np.float32)
        tracker.update(det)
        assert len(tracker.tracks) == 1

        empty = np.zeros((0, 6), dtype=np.float32)
        # Frame 2: miss 1 -> LOST
        tracker.update(empty)
        assert len(tracker.tracks) == 1
        assert tracker.tracks[0].state == TrackState.LOST

        # Frame 3: miss 2 -> LOST
        tracker.update(empty)
        assert len(tracker.tracks) == 1

        # Frame 4: miss 3 (> max_age=2) -> REMOVED
        tracker.update(empty)
        assert len(tracker.tracks) == 0

        # Test reset
        tracker.update(det)
        assert len(tracker.tracks) == 1
        tracker.reset()
        assert len(tracker.tracks) == 0
        assert tracker.frame_count == 0

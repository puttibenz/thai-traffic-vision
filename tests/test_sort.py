"""Unit and integration tests for SortTracker and Track lifecycle (Issue #18 / W05-3)."""

from __future__ import annotations

import numpy as np

from src.tracking.sort import SortTracker, Track, TrackState


class TestSortTrackerLifecycle:
    def setup_method(self):
        Track.reset_counter()

    def test_monotonic_track_id_increment(self):
        tracker = SortTracker(min_hits=1)
        # Frame 1: 2 distinct detections
        dets_f1 = np.array(
            [
                [10, 10, 50, 50, 0.9, 0],
                [100, 100, 160, 160, 0.85, 1],
            ],
            dtype=np.float32,
        )
        tracks_f1 = tracker.update(dets_f1)
        assert len(tracks_f1) == 2
        assert tracks_f1[0].track_id == 1
        assert tracks_f1[1].track_id == 2

        # Frame 2: 1 existing vehicle + 1 completely new vehicle
        dets_f2 = np.array(
            [
                [12, 11, 52, 51, 0.92, 0],  # matches Track 1
                [300, 300, 400, 400, 0.77, 2],  # new vehicle -> Track 3
            ],
            dtype=np.float32,
        )
        tracks_f2 = tracker.update(dets_f2)
        ids_f2 = [t.track_id for t in tracks_f2]
        assert 1 in ids_f2
        assert 3 in ids_f2

    def test_promotion_from_tentative_to_confirmed(self):
        """Track starts Tentative and becomes Confirmed only after min_hits consecutive frames."""
        tracker = SortTracker(min_hits=3)
        # Advance frame_count past initial grace period so min_hits is strictly enforced
        tracker.frame_count = 10

        det = np.array([[50, 50, 100, 100, 0.9, 0]], dtype=np.float32)

        # Hit 1: Tentative (not emitted in output)
        out1 = tracker.update(det)
        assert len(out1) == 0
        assert tracker.tracks[0].state == TrackState.TENTATIVE

        # Hit 2: Tentative (not emitted)
        out2 = tracker.update(det)
        assert len(out2) == 0
        assert tracker.tracks[0].state == TrackState.TENTATIVE

        # Hit 3: Reached min_hits=3 -> Confirmed!
        out3 = tracker.update(det)
        assert len(out3) == 1
        assert out3[0].state == TrackState.CONFIRMED

    def test_track_recovery_after_temporary_occlusion(self):
        """A tracked vehicle missing for 2 frames recovers same track_id when re-observed."""
        tracker = SortTracker(max_age=5, min_hits=1)

        # Frame 1 to 3: vehicle moving steadily
        box = np.array([100.0, 100.0, 150.0, 150.0, 0.9, 0], dtype=np.float32)
        for _ in range(3):
            tracker.update(box[None, :])
            box[0] += 5
            box[2] += 5

        orig_id = tracker.tracks[0].track_id

        # Frames 4 & 5: vehicle occluded (0 detections)
        empty = np.zeros((0, 6), dtype=np.float32)
        tracker.update(empty)
        tracker.update(empty)
        assert len(tracker.tracks) == 1
        assert tracker.tracks[0].time_since_update == 2
        assert tracker.tracks[0].state == TrackState.LOST

        # Frame 6: vehicle re-emerges near predicted position
        box[0] += 15  # moved forward across 3 missing frames
        box[2] += 15
        recovered_tracks = tracker.update(box[None, :])

        assert len(recovered_tracks) == 1
        assert recovered_tracks[0].track_id == orig_id
        assert recovered_tracks[0].state == TrackState.CONFIRMED

    def test_removal_after_max_age_exceeded(self):
        """Track is pruned from memory once time_since_update > max_age."""
        tracker = SortTracker(max_age=3, min_hits=1)
        det = np.array([[20, 20, 60, 60, 0.8, 0]], dtype=np.float32)
        tracker.update(det)
        assert len(tracker.tracks) == 1

        empty = np.zeros((0, 6), dtype=np.float32)
        # Miss 1, 2, 3 -> age 3 <= max_age
        for _ in range(3):
            tracker.update(empty)
        assert len(tracker.tracks) == 1

        # Miss 4 -> age 4 > max_age -> removed
        tracker.update(empty)
        assert len(tracker.tracks) == 0

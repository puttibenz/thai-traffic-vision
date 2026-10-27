"""Unit tests for track-level quality-weighted plate consensus voting.

Phase 3 / Week 11 Test Suite (Issue #60 / W11-3).
Tests:
- compute_frame_weight: capping, zero protection, error contracts
- TrackPlateVoter: single-frame, multi-frame noisy, character-level consensus,
  tie-breaking, province voting, and history pruning
"""

from __future__ import annotations

import pytest

from src.alpr.vote import (
    FramePlateObservation,
    TrackPlateVoter,
    compute_frame_weight,
)


class TestFrameWeightComputation:
    """Tests for compute_frame_weight."""

    def test_compute_frame_weight_normal_and_capping(self) -> None:
        # Normal scaling at sharpness_ref = 500: sharpness 250 -> score 0.5
        w1 = compute_frame_weight(
            ocr_conf=1.0, sharpness=250.0, format_bonus=1.0, sharpness_ref=500.0
        )
        assert pytest.approx(w1, rel=1e-3) == 0.5

        # Capped scaling: sharpness 5000 -> score capped at 2.0
        w2 = compute_frame_weight(
            ocr_conf=1.0, sharpness=5000.0, format_bonus=1.0, sharpness_ref=500.0
        )
        assert pytest.approx(w2, rel=1e-3) == 2.0

        # With format bonus 1.5
        w3 = compute_frame_weight(
            ocr_conf=0.8, sharpness=250.0, format_bonus=1.5, sharpness_ref=500.0
        )
        assert pytest.approx(w3, rel=1e-3) == 0.8 * 0.5 * 1.5

    def test_compute_frame_weight_zero_sharpness_and_zero_conf(self) -> None:
        # Zero or negative sharpness protected by max(sharpness, 1.0)
        w_zero_sh = compute_frame_weight(
            ocr_conf=0.9, sharpness=0.0, format_bonus=1.0, sharpness_ref=500.0
        )
        assert w_zero_sh > 0.0

        # Zero conf protected by clip min 1e-3
        w_zero_conf = compute_frame_weight(
            ocr_conf=0.0, sharpness=250.0, format_bonus=1.0, sharpness_ref=500.0
        )
        assert w_zero_conf > 0.0

        # Format bonus <= 0.0 returns 0.0
        w_zero_bonus = compute_frame_weight(
            ocr_conf=0.9, sharpness=250.0, format_bonus=0.0, sharpness_ref=500.0
        )
        assert w_zero_bonus == 0.0

    def test_compute_frame_weight_invalid_sharpness_ref(self) -> None:
        with pytest.raises(ValueError, match="sharpness_ref must be > 0"):
            compute_frame_weight(ocr_conf=0.9, sharpness=100.0, sharpness_ref=0.0)


class TestTrackPlateVoter:
    """Tests for TrackPlateVoter consensus engine."""

    def test_voter_invalid_init_params(self) -> None:
        with pytest.raises(ValueError, match="max_history must be >= 1"):
            TrackPlateVoter(max_history=0)
        with pytest.raises(ValueError, match="sharpness_ref must be > 0"):
            TrackPlateVoter(sharpness_ref=-10.0)

    def test_voter_single_frame_observation(self) -> None:
        voter = TrackPlateVoter()
        res = voter.add_observation(
            track_id=1,
            obs=FramePlateObservation(
                plate_text="3กธ5415",
                ocr_conf=0.95,
                sharpness=600.0,
                province="กรุงเทพมหานคร",
            ),
        )
        assert res.track_id == 1
        assert res.plate_number == "3กธ5415"
        assert res.display_text == "3กธ 5415"
        assert res.province == "กรุงเทพมหานคร"
        assert res.is_valid_format is True
        assert res.num_frames == 1
        assert res.confidence > 0.8

    def test_voter_sharp_valid_frame_beats_blurry_wrong_frames(self) -> None:
        voter = TrackPlateVoter()
        # 2 blurry frames predicting wrong text with low confidence
        voter.add_observation(1, FramePlateObservation("3กย541", 0.5, 40.0))
        voter.add_observation(1, FramePlateObservation("3กย541", 0.5, 45.0))

        # 1 sharp frame predicting correct valid plate with high confidence
        res = voter.add_observation(1, FramePlateObservation("3กธ5415", 0.95, 1200.0))
        assert res.plate_number == "3กธ5415"
        assert res.is_valid_format is True

    def test_voter_character_level_consensus_recovery(self) -> None:
        # Recover correct plate when different positions are slightly noisy across frames
        # Frame 1: 3กย5415 (confused consonant at pos 2)
        # Frame 2: 3กธ5418 (confused digit at pos 6)
        # Frame 3: 3กธ5415 (correct)
        voter = TrackPlateVoter()
        voter.add_observation(1, FramePlateObservation("3กย5415", 0.8, 300.0))
        voter.add_observation(1, FramePlateObservation("3กธ5418", 0.8, 300.0))
        res = voter.add_observation(1, FramePlateObservation("3กธ5415", 0.85, 400.0))
        assert res.plate_number == "3กธ5415"

    def test_voter_integrates_plate_format_correction(self) -> None:
        # Frame with leading border noise '1' trimmed by format corrector
        voter = TrackPlateVoter()
        res = voter.add_observation(1, FramePlateObservation("13กก5659", 0.9, 500.0))
        assert res.plate_number == "3กก5659"
        assert res.is_valid_format is True

    def test_voter_province_weighted_voting_and_abbreviations(self) -> None:
        voter = TrackPlateVoter()
        # Frame 1: colloquial abbreviation 'กทม'
        voter.add_observation(1, FramePlateObservation("3กธ5415", 0.8, 300.0, province="กทม"))
        # Frame 2: weak blurry incorrect province
        voter.add_observation(1, FramePlateObservation("3กธ5415", 0.8, 50.0, province="ชลบุรี"))
        # Frame 3: official name
        res = voter.add_observation(
            1, FramePlateObservation("3กธ5415", 0.9, 600.0, province="กรุงเทพมหานคร")
        )
        assert res.province == "กรุงเทพมหานคร"

    def test_voter_tie_breaking_by_validity_then_sharpness(self) -> None:
        voter = TrackPlateVoter()
        # Equal conf & sharpness, but one is valid format and the other is invalid
        voter.add_observation(1, FramePlateObservation("999999", 0.9, 400.0))  # Invalid
        res = voter.add_observation(1, FramePlateObservation("3กธ5415", 0.9, 400.0))  # Valid
        assert res.plate_number == "3กธ5415"
        assert res.is_valid_format is True

    def test_voter_all_empty_observations(self) -> None:
        voter = TrackPlateVoter()
        voter.add_observation(1, FramePlateObservation("", 0.0, 50.0))
        res = voter.add_observation(1, FramePlateObservation("", 0.0, 100.0))
        assert res.plate_number == ""
        assert res.display_text == ""
        assert res.province == ""
        assert res.confidence == 0.0
        assert res.is_valid_format is False
        assert res.num_frames == 2
        assert res.total_weight == 0.0

    def test_voter_max_history_fifo_pruning(self) -> None:
        voter = TrackPlateVoter(max_history=3)
        for i in range(5):
            voter.add_observation(1, FramePlateObservation(f"3กธ541{i}", 0.8, 200.0))
        res = voter.get_result(1)
        assert res is not None
        assert res.num_frames == 3

    def test_voter_multiple_independent_tracks(self) -> None:
        voter = TrackPlateVoter()
        voter.add_observation(101, FramePlateObservation("3กธ5415", 0.9, 500.0))
        voter.add_observation(202, FramePlateObservation("วฉ1858", 0.9, 500.0))

        res101 = voter.get_result(101)
        res202 = voter.get_result(202)
        assert res101 is not None and res101.plate_number == "3กธ5415"
        assert res202 is not None and res202.plate_number == "วฉ1858"

    def test_voter_get_result_and_reset_and_clear(self) -> None:
        voter = TrackPlateVoter()
        assert voter.get_result(999) is None

        voter.add_observation(1, FramePlateObservation("3กธ5415", 0.9, 500.0))
        assert voter.get_result(1) is not None

        voter.reset_track(1)
        assert voter.get_result(1) is None

        voter.add_observation(2, FramePlateObservation("วฉ1858", 0.9, 500.0))
        voter.clear()
        assert voter.get_result(2) is None

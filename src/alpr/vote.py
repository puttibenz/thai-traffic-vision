"""Module for track-level quality-weighted voting for Thai ALPR.

Phase 3 / Week 11 Core ALPR Track Consensus Engine (Issue #59 / W11-2).
Features:
- FramePlateObservation & TrackVoteResult dataclasses
- compute_frame_weight: Combines OCR confidence, Laplacian sharpness, and plate format bonus
- TrackPlateVoter: Accumulates multi-frame observations per vehicle track and computes
  a robust consensus via 2-Step Hybrid Voting (Sequence & Character-wise Consensus)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.alpr.plate_format import correct_plate_text, format_plate_display
from src.alpr.province import match_thai_province
from src.evaluation.ocr_eval import compute_cer


@dataclass
class FramePlateObservation:
    """Single-frame observation of a vehicle license plate within a video track."""

    plate_text: str
    ocr_conf: float
    sharpness: float
    province: str = ""
    province_conf: float = 1.0


@dataclass
class TrackVoteResult:
    """Consolidated consensus voting result for a single vehicle track."""

    track_id: int | str
    plate_number: str  # Compact e.g. "3กธ5415"
    display_text: str  # Formatted e.g. "3กธ 5415"
    province: str  # Matched 77 province name e.g. "กรุงเทพมหานคร"
    confidence: float  # Weighted confidence in [0.0, 1.0]
    is_valid_format: bool  # True if plate_number matches Thai plate format regex
    num_frames: int  # Total observations stored in history
    total_weight: float  # Cumulative voting weight for valid frames


def compute_frame_weight(
    ocr_conf: float,
    sharpness: float,
    format_bonus: float = 1.0,
    sharpness_ref: float = 500.0,
) -> float:
    """Compute voting weight for a single frame observation.

    Formula:
        weight = (
            clip(ocr_conf, 1e-3, 1.0)
            * min(max(sharpness, 1.0) / sharpness_ref, 2.0)
            * format_bonus
        )

    Args:
        ocr_conf: Confidence of OCR sequence prediction in [0.0, 1.0].
        sharpness: Variance of Laplacian sharpness score.
        format_bonus: Format validity multiplier (default 1.0, or 1.5 for valid plates).
        sharpness_ref: Normalization baseline sharpness (default 500.0).

    Returns:
        Positive float weight value >= 0.0.

    Raises:
        ValueError: If sharpness_ref <= 0.0.
    """
    if sharpness_ref <= 0.0:
        raise ValueError("sharpness_ref must be > 0")

    if format_bonus <= 0.0:
        return 0.0

    c = float(np.clip(ocr_conf, 1e-3, 1.0))
    sharpness_score = min(max(float(sharpness), 1.0) / float(sharpness_ref), 2.0)
    return float(c * sharpness_score * float(format_bonus))


class TrackPlateVoter:
    """Track-level accumulator and consensus voter for multi-frame license plate recognition."""

    def __init__(
        self,
        max_history: int = 50,
        sharpness_ref: float = 500.0,
    ) -> None:
        """Initialize TrackPlateVoter.

        Args:
            max_history: Maximum number of frames to retain per track (FIFO pruning).
            sharpness_ref: Reference Laplacian variance for weight scaling.

        Raises:
            ValueError: If max_history < 1 or sharpness_ref <= 0.0.
        """
        if max_history < 1:
            raise ValueError("max_history must be >= 1")
        if sharpness_ref <= 0.0:
            raise ValueError("sharpness_ref must be > 0")

        self.max_history = max_history
        self.sharpness_ref = sharpness_ref
        self._history: dict[int | str, list[FramePlateObservation]] = {}

    def add_observation(
        self,
        track_id: int | str,
        obs: FramePlateObservation,
    ) -> TrackVoteResult:
        """Add a frame observation for a vehicle track and compute updated consensus.

        Args:
            track_id: Persistent identifier of vehicle track.
            obs: Single-frame observation containing text, conf, sharpness, and province.

        Returns:
            TrackVoteResult with consensus plate number, province, and confidence.
        """
        track_list = self._history.setdefault(track_id, [])
        track_list.append(obs)
        if len(track_list) > self.max_history:
            self._history[track_id] = track_list[-self.max_history :]

        return self._compute_vote(track_id)

    def get_result(self, track_id: int | str) -> TrackVoteResult | None:
        """Retrieve current consensus result for a track without adding new observation.

        Args:
            track_id: Persistent identifier of vehicle track.

        Returns:
            TrackVoteResult if track exists in history, None otherwise.
        """
        if track_id not in self._history or not self._history[track_id]:
            return None
        return self._compute_vote(track_id)

    def reset_track(self, track_id: int | str) -> None:
        """Clear observations for a specific track ID."""
        self._history.pop(track_id, None)

    def clear(self) -> None:
        """Clear all track histories."""
        self._history.clear()

    def _compute_vote(self, track_id: int | str) -> TrackVoteResult:
        """Internal computation of 2-Step Hybrid Voting consensus."""
        obs_list = self._history.get(track_id, [])
        num_frames = len(obs_list)

        # -------------------------------------------------------------------------
        # Part A: Plate Number Consensus
        # -------------------------------------------------------------------------
        valid_items: list[tuple[str, bool, float, float, float]] = []
        for obs in obs_list:
            corr_text, is_val, fmt_bonus = correct_plate_text(obs.plate_text)
            if corr_text != "":
                w = compute_frame_weight(obs.ocr_conf, obs.sharpness, fmt_bonus, self.sharpness_ref)
                valid_items.append(
                    (
                        corr_text,
                        is_val,
                        w,
                        float(obs.sharpness),
                        float(np.clip(obs.ocr_conf, 0.0, 1.0)),
                    )
                )

        if not valid_items:
            best_plate = ""
            is_valid_fmt = False
            plate_conf = 0.0
            total_w = 0.0
        else:
            total_w = sum(item[2] for item in valid_items)

            # Step A.1: Sequence-level Weighted Tally
            seq_weights: dict[str, float] = {}
            seq_max_sharpness: dict[str, float] = {}
            seq_is_valid: dict[str, bool] = {}

            for text, is_val, w, sh, _ in valid_items:
                seq_weights[text] = seq_weights.get(text, 0.0) + w
                seq_max_sharpness[text] = max(seq_max_sharpness.get(text, 0.0), sh)
                seq_is_valid[text] = is_val

            best_seq = max(
                seq_weights.keys(),
                key=lambda t: (
                    round(seq_weights[t], 8),
                    int(seq_is_valid[t]),
                    seq_max_sharpness[t],
                ),
            )

            # Step A.2: Structure Grouping & Character-wise Consensus
            def structure_key(text: str) -> tuple[str, ...]:
                return tuple("D" if ch.isdigit() else "C" for ch in text)

            struct_weights: dict[tuple[str, ...], float] = {}
            has_any_valid_format = any(item[1] for item in valid_items)

            for text, is_val, w, _, _ in valid_items:
                if has_any_valid_format and not is_val:
                    continue
                s_key = structure_key(text)
                struct_weights[s_key] = struct_weights.get(s_key, 0.0) + w

            if struct_weights:
                best_struct = max(struct_weights.keys(), key=lambda k: round(struct_weights[k], 8))
                struct_candidates = [
                    item for item in valid_items if structure_key(item[0]) == best_struct
                ]
            else:
                best_struct = structure_key(best_seq)
                struct_candidates = [
                    item for item in valid_items if structure_key(item[0]) == best_struct
                ]

            # Vote character-wise across positions
            best_chars: list[str] = []
            for pos in range(len(best_struct)):
                char_weights: dict[str, float] = {}
                char_max_sharpness: dict[str, float] = {}
                for text, _, w, sh, _ in struct_candidates:
                    ch = text[pos]
                    char_weights[ch] = char_weights.get(ch, 0.0) + w
                    char_max_sharpness[ch] = max(char_max_sharpness.get(ch, 0.0), sh)

                best_ch = max(
                    char_weights.keys(),
                    key=lambda c: (round(char_weights[c], 8), char_max_sharpness[c]),
                )
                best_chars.append(best_ch)

            char_voted_raw = "".join(best_chars)
            char_voted_plate, char_is_val, _ = correct_plate_text(char_voted_raw)

            if char_is_val or not has_any_valid_format:
                best_plate = char_voted_plate
                is_valid_fmt = char_is_val
            else:
                best_plate = best_seq
                is_valid_fmt = seq_is_valid[best_seq]

            # Step A.3: Confidence Estimation
            conf_numer = 0.0
            for text, _, w, _, o_conf in valid_items:
                c_err = compute_cer(text, best_plate, normalize=False)
                agreement = 1.0 - min(1.0, c_err)
                conf_numer += w * agreement * o_conf

            raw_plate_conf = conf_numer / max(total_w, 1e-6)
            plate_conf = round(float(np.clip(raw_plate_conf, 0.0, 1.0)), 4)

        # -------------------------------------------------------------------------
        # Part B: Province Consensus
        # -------------------------------------------------------------------------
        prov_weights: dict[str, float] = {}
        prov_max_sharpness: dict[str, float] = {}

        for obs in obs_list:
            if obs.province and obs.province.strip():
                matched_prov, match_sim = match_thai_province(obs.province)
                if matched_prov:
                    w_p = compute_frame_weight(
                        obs.province_conf * max(match_sim, 0.1),
                        obs.sharpness,
                        1.0,
                        self.sharpness_ref,
                    )
                    prov_weights[matched_prov] = prov_weights.get(matched_prov, 0.0) + w_p
                    prov_max_sharpness[matched_prov] = max(
                        prov_max_sharpness.get(matched_prov, 0.0), obs.sharpness
                    )

        if prov_weights:
            best_prov = max(
                prov_weights.keys(),
                key=lambda p: (round(prov_weights[p], 8), prov_max_sharpness[p]),
            )
        else:
            best_prov = ""

        return TrackVoteResult(
            track_id=track_id,
            plate_number=best_plate,
            display_text=format_plate_display(best_plate),
            province=best_prov,
            confidence=plate_conf,
            is_valid_format=is_valid_fmt,
            num_frames=num_frames,
            total_weight=round(total_w, 4),
        )

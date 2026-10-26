"""Module for evaluating OCR performance on Thai license plates.

Phase 3 / Week 9 Core Evaluation Metrics (Issue #41 / W09-3).
Provides:
- normalize_plate_text: Text normalization removing whitespace, hyphens, and invalid chars
- normalize_province_text: Normalization and abbreviation mapping for Thai provinces
- levenshtein_distance: Space-efficient dynamic programming edit distance
- compute_cer: Character Error Rate calculation
- match_closest_province: Fuzzy matching against 77 Thai provinces
- evaluate_ocr_predictions: Batch evaluation returning structured OCREvalReport
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.alpr.synth import THAI_PLATE_CHARSET, THAI_PROVINCES


@dataclass
class OCREvalReport:
    """Evaluation metrics summary for Thai ALPR OCR."""

    total_samples: int
    plate_cer: float  # Micro CER: Total edit distance / Total GT characters
    plate_mean_cer: float  # Macro CER: Mean of per-sample CER
    plate_exact_match: float  # Proportion of exact plate number matches [0.0, 1.0]
    province_accuracy: float  # Proportion of exact province matches [0.0, 1.0]
    full_plate_exact_match: float  # Both plate number and province match [0.0, 1.0]


# Common Thai province abbreviations mapping
PROVINCE_ABBREVIATIONS: dict[str, str] = {
    "กทม": "กรุงเทพมหานคร",
    "กทม.": "กรุงเทพมหานคร",
    "อยุธยา": "พระนครศรีอยุธยา",
    "โคราช": "นครราชสีมา",
    "นครศรี": "นครศรีธรรมราช",
}


def normalize_plate_text(text: str, keep_only_charset: bool = True) -> str:
    """Normalize license plate text per DEC-007 contract.

    Removes whitespace, hyphens, punctuation, and optionally filters out characters
    not present in the 52-character Thai plate charset.

    Args:
        text: Raw OCR prediction or label string.
        keep_only_charset: If True, filters out chars not in THAI_PLATE_CHARSET.

    Returns:
        Cleaned, compact alphanumeric string (e.g., '1กข1234').
    """
    if not text:
        return ""

    # Remove all whitespace, hyphens, periods, and common noise characters
    cleaned = re.sub(r"[\s\-_.,/\\:;*~`'\"|]+", "", text.strip())

    if keep_only_charset:
        valid_set = set(THAI_PLATE_CHARSET)
        cleaned = "".join(ch for ch in cleaned if ch in valid_set)

    return cleaned


def normalize_province_text(text: str) -> str:
    """Normalize Thai province name and resolve common colloquial abbreviations.

    Args:
        text: Raw province text prediction.

    Returns:
        Canonical Thai province string.
    """
    if not text:
        return ""

    cleaned = re.sub(r"[\s\-_/\\:;*~`'\"|]+", "", text.strip())

    # Check abbreviation map
    if cleaned in PROVINCE_ABBREVIATIONS:
        return PROVINCE_ABBREVIATIONS[cleaned]

    return cleaned


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute the minimum edit distance (Levenshtein distance) between two strings.

    Uses space-optimized dynamic programming requiring O(min(len(s1), len(s2))) space.
    Counts insertions, deletions, and substitutions with unit cost (1).

    Args:
        s1: First string.
        s2: Second string.

    Returns:
        Integer edit distance >= 0.
    """
    if s1 == s2:
        return 0
    if len(s1) == 0:
        return len(s2)
    if len(s2) == 0:
        return len(s1)

    # Ensure s2 is the shorter string for O(min(M, N)) memory consumption
    if len(s1) < len(s2):
        s1, s2 = s2, s1

    prev_row = list(range(len(s2) + 1))
    curr_row = [0] * (len(s2) + 1)

    for i, c1 in enumerate(s1):
        curr_row[0] = i + 1
        for j, c2 in enumerate(s2):
            insertions = curr_row[j] + 1
            deletions = prev_row[j + 1] + 1
            substitutions = prev_row[j] + (0 if c1 == c2 else 1)
            curr_row[j + 1] = min(insertions, deletions, substitutions)
        prev_row, curr_row = curr_row, prev_row

    return prev_row[len(s2)]


def compute_cer(pred: str, target: str, normalize: bool = True) -> float:
    """Compute Character Error Rate (CER) between predicted and target text.

    CER = Levenshtein_distance(pred, target) / len(target)

    Args:
        pred: Predicted text string.
        target: Ground truth text string.
        normalize: If True, normalizes plate text before computing CER.

    Returns:
        Float CER >= 0.0 (where 0.0 indicates 100% exact match).
    """
    p = normalize_plate_text(pred) if normalize else pred
    t = normalize_plate_text(target) if normalize else target

    if len(t) == 0:
        return 1.0 if len(p) > 0 else 0.0

    dist = levenshtein_distance(p, t)
    return float(dist / len(t))


def match_closest_province(
    pred_province: str,
    candidates: tuple[str, ...] | list[str] = THAI_PROVINCES,
) -> tuple[str, int]:
    """Find the closest Thai province from the 77-province closed set using Levenshtein distance.

    Args:
        pred_province: Raw or normalized province string.
        candidates: Sequence of valid province names.

    Returns:
        Tuple of (best_matching_province, edit_distance).
    """
    clean_pred = normalize_province_text(pred_province)
    if not clean_pred:
        return candidates[0], len(candidates[0])

    # Direct match check
    if clean_pred in candidates:
        return clean_pred, 0

    best_match = candidates[0]
    min_dist = 999999

    for cand in candidates:
        d = levenshtein_distance(clean_pred, cand)
        if d < min_dist:
            min_dist = d
            best_match = cand
            if d == 0:
                break

    return best_match, min_dist


def evaluate_ocr_predictions(
    predictions: list[tuple[str, str]],
    targets: list[tuple[str, str]],
) -> OCREvalReport:
    """Evaluate batch of OCR predictions against ground truth targets.

    Args:
        predictions: List of (pred_plate_number, pred_province) tuples.
        targets: List of (gt_plate_number, gt_province) tuples.

    Returns:
        OCREvalReport containing CER and Exact Match statistics.
    """
    total = len(targets)
    if total == 0:
        return OCREvalReport(
            total_samples=0,
            plate_cer=0.0,
            plate_mean_cer=0.0,
            plate_exact_match=0.0,
            province_accuracy=0.0,
            full_plate_exact_match=0.0,
        )

    total_edit_dist = 0
    total_gt_chars = 0
    sample_cers: list[float] = []

    exact_plate_count = 0
    exact_province_count = 0
    full_exact_count = 0

    for i in range(total):
        pred_plate, pred_prov = predictions[i] if i < len(predictions) else ("", "")
        gt_plate, gt_prov = targets[i]

        norm_pred_plate = normalize_plate_text(pred_plate)
        norm_gt_plate = normalize_plate_text(gt_plate)

        # Province matching
        norm_gt_prov = normalize_province_text(gt_prov)
        matched_pred_prov, _ = match_closest_province(pred_prov)

        dist = levenshtein_distance(norm_pred_plate, norm_gt_plate)
        gt_len = len(norm_gt_plate)

        total_edit_dist += dist
        total_gt_chars += gt_len

        cer_i = dist / max(gt_len, 1)
        sample_cers.append(cer_i)

        is_plate_match = norm_pred_plate == norm_gt_plate
        is_prov_match = matched_pred_prov == norm_gt_prov

        if is_plate_match:
            exact_plate_count += 1
        if is_prov_match:
            exact_province_count += 1
        if is_plate_match and is_prov_match:
            full_exact_count += 1

    micro_cer = float(total_edit_dist / max(total_gt_chars, 1))
    macro_cer = float(sum(sample_cers) / total)

    return OCREvalReport(
        total_samples=total,
        plate_cer=round(micro_cer, 4),
        plate_mean_cer=round(macro_cer, 4),
        plate_exact_match=round(exact_plate_count / total, 4),
        province_accuracy=round(exact_province_count / total, 4),
        full_plate_exact_match=round(full_exact_count / total, 4),
    )

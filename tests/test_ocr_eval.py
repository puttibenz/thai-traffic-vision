"""Unit tests for OCR evaluation metrics (Issue #43 / W09-5).

Tests:
- Plate text normalization per DEC-007
- Province normalization and abbreviation mapping
- Levenshtein distance dynamic programming correctness
- Character Error Rate (CER) calculation
- Closed-set 77 province fuzzy matching
- Batch evaluation and structured OCREvalReport
"""

from __future__ import annotations

import pytest

from src.evaluation.ocr_eval import (
    OCREvalReport,
    compute_cer,
    evaluate_ocr_predictions,
    levenshtein_distance,
    match_closest_province,
    normalize_plate_text,
    normalize_province_text,
)


class TestTextNormalization:
    """Tests for normalize_plate_text and normalize_province_text."""

    def test_normalize_plate_text_strips_spaces_and_symbols(self) -> None:
        assert normalize_plate_text(" 1กข-1234 ") == "1กข1234"
        assert normalize_plate_text("1 กข 1234") == "1กข1234"
        assert normalize_plate_text("กข. 99") == "กข99"

    def test_normalize_plate_text_filters_invalid_charset(self) -> None:
        # 'A' and 'ฃ' are not in DEC-007 52-char charset
        assert normalize_plate_text("1กA1234") == "1ก1234"
        assert normalize_plate_text("ฃ1234") == "1234"

    def test_normalize_province_abbreviations(self) -> None:
        assert normalize_province_text("กทม") == "กรุงเทพมหานคร"
        assert normalize_province_text("กทม.") == "กรุงเทพมหานคร"
        assert normalize_province_text("อยุธยา") == "พระนครศรีอยุธยา"
        assert normalize_province_text("เชียงใหม่") == "เชียงใหม่"


class TestLevenshteinDistance:
    """Tests for levenshtein_distance function."""

    def test_identical_strings(self) -> None:
        assert levenshtein_distance("", "") == 0
        assert levenshtein_distance("1กข1234", "1กข1234") == 0

    def test_empty_string_cases(self) -> None:
        assert levenshtein_distance("", "123") == 3
        assert levenshtein_distance("abc", "") == 3

    def test_single_operations(self) -> None:
        # Substitution
        assert levenshtein_distance("1กข1234", "1กช1234") == 1
        # Insertion
        assert levenshtein_distance("1กข123", "1กข1234") == 1
        # Deletion
        assert levenshtein_distance("1กข1234", "1กข123") == 1


class TestCERCalculation:
    """Tests for compute_cer function."""

    def test_exact_match_cer_zero(self) -> None:
        assert compute_cer("1กข 1234", "1กข1234") == 0.0

    def test_cer_with_substitutions(self) -> None:
        # 1 edit distance over 7 characters = 1 / 7
        cer = compute_cer("1กช1234", "1กข1234")
        assert pytest.approx(cer, rel=1e-3) == 1.0 / 7.0

    def test_empty_target(self) -> None:
        assert compute_cer("123", "") == 1.0
        assert compute_cer("", "") == 0.0


class TestProvinceFuzzyMatching:
    """Tests for match_closest_province."""

    def test_exact_province_match(self) -> None:
        match, dist = match_closest_province("ชลบุรี")
        assert match == "ชลบุรี"
        assert dist == 0

    def test_typo_correction(self) -> None:
        # Missing 'เ' in เชียงใหม่
        match, dist = match_closest_province("ชียงใหม่")
        assert match == "เชียงใหม่"
        assert dist == 1


class TestBatchEvaluation:
    """Tests for evaluate_ocr_predictions."""

    def test_batch_evaluation_metrics(self) -> None:
        preds = [
            ("1กข 1234", "กรุงเทพมหานคร"),
            ("2กข 9999", "นนทบุรี"),  # Exact match
            ("3กก 1111", "ชลบุรี"),  # 1 char error in plate: 3กก vs 3กข
        ]
        targets = [
            ("1กข1234", "กรุงเทพมหานคร"),
            ("2กข9999", "นนทบุรี"),
            ("3กข1111", "ชลบุรี"),
        ]

        report = evaluate_ocr_predictions(preds, targets)

        assert isinstance(report, OCREvalReport)
        assert report.total_samples == 3
        assert report.province_accuracy == 1.0  # All provinces matched
        # 2 out of 3 plates are exact matches
        assert pytest.approx(report.plate_exact_match, rel=1e-2) == 2.0 / 3.0
        assert pytest.approx(report.full_plate_exact_match, rel=1e-2) == 2.0 / 3.0
        # Total edit dist = 0 + 0 + 1 = 1, total chars = 7 + 7 + 7 = 21 -> CER = 1 / 21
        assert pytest.approx(report.plate_cer, rel=1e-2) == 1.0 / 21.0

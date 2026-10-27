"""Unit tests for Thai license plate format validation and positional correction.

Phase 3 / Week 11 Test Suite (Issue #60 / W11-3).
Tests:
- is_valid_thai_plate: 2-char standard and 1-char auction plates
- correct_plate_text: border noise trimming, positional digit/consonant substitution
- format_plate_display: presentation spacing
"""

from __future__ import annotations

from src.alpr.plate_format import (
    correct_plate_text,
    format_plate_display,
    is_valid_thai_plate,
)


class TestPlateFormatValidation:
    """Tests for is_valid_thai_plate regex validation."""

    def test_valid_standard_2char_with_leading_digit(self) -> None:
        assert is_valid_thai_plate("1กข1234") is True
        assert is_valid_thai_plate("3กธ5415") is True
        assert is_valid_thai_plate("9ฮฮ9") is True
        assert is_valid_thai_plate("7กศ4869") is True

    def test_valid_standard_2char_without_leading_digit(self) -> None:
        assert is_valid_thai_plate("วฉ1858") is True
        assert is_valid_thai_plate("ฌบ445") is True
        assert is_valid_thai_plate("กข1") is True
        assert is_valid_thai_plate("ศม8182") is True

    def test_valid_single_char_auction_plate(self) -> None:
        assert is_valid_thai_plate("ก7375", allow_single_consonant=True) is True
        assert is_valid_thai_plate("ก7375", allow_single_consonant=False) is False
        assert is_valid_thai_plate("1ก9999", allow_single_consonant=True) is True

    def test_invalid_leading_zero_in_prefix_or_number(self) -> None:
        # Plates cannot start with 0 in prefix, and number part cannot start with 0
        assert is_valid_thai_plate("0กข1234") is False
        assert is_valid_thai_plate("1กข0123") is False
        assert is_valid_thai_plate("กข0") is False

    def test_invalid_obsolete_consonants_and_english(self) -> None:
        # Obsolete consonants ฃ, ฅ and English letters are filtered or rejected
        assert is_valid_thai_plate("1ฃข1234") is False
        assert is_valid_thai_plate("1ฅข1234") is False
        assert is_valid_thai_plate("1AB1234") is False

    def test_invalid_too_many_digits_or_empty(self) -> None:
        assert is_valid_thai_plate("") is False
        assert is_valid_thai_plate("   ") is False
        assert is_valid_thai_plate("1กข12345") is False  # 5 digits exceeds standard 4
        assert is_valid_thai_plate("1234") is False  # No consonants


class TestPlateTextCorrection:
    """Tests for correct_plate_text heuristic corrector and format bonus."""

    def test_correct_plate_text_already_valid_standard(self) -> None:
        text, valid, bonus = correct_plate_text("3กธ 5415")
        assert text == "3กธ5415"
        assert valid is True
        assert bonus == 1.5

    def test_correct_plate_text_auction_plate_bonus(self) -> None:
        text, valid, bonus = correct_plate_text("ก 7375")
        assert text == "ก7375"
        assert valid is True
        assert bonus == 1.2

    def test_correct_plate_text_trims_leading_border_one(self) -> None:
        # Spurious '1' from left plate border should be stripped when >= 2 digits precede consonants
        text, valid, bonus = correct_plate_text("13กก5659")
        assert text == "3กก5659"
        assert valid is True
        assert bonus == 1.5

        text2, valid2, bonus2 = correct_plate_text("14กฉ1134")
        assert text2 == "4กฉ1134"
        assert valid2 is True
        assert bonus2 == 1.5

    def test_correct_plate_text_trims_trailing_border_one(self) -> None:
        # Spurious '1' at end of 5-digit number section should be trimmed
        text, valid, bonus = correct_plate_text("3กก56591")
        assert text == "3กก5659"
        assert valid is True
        assert bonus == 1.5

    def test_correct_plate_text_fixes_digit_in_consonant_slot(self) -> None:
        # '0' in consonant position converted to 'อ'
        text, valid, bonus = correct_plate_text("ก01234")
        assert text == "กอ1234"
        assert valid is True
        assert bonus == 1.5

        text2, valid2, bonus2 = correct_plate_text("1ก0234")
        assert text2 == "1กอ234"
        assert valid2 is True
        assert bonus2 == 1.5

    def test_correct_plate_text_fixes_consonant_in_digit_slot(self) -> None:
        # Thai consonants in number section converted to corresponding digits
        text, valid, bonus = correct_plate_text("3กธ541ร")
        assert text == "3กธ5415"
        assert valid is True
        assert bonus == 1.5

        text2, valid2, bonus2 = correct_plate_text("3กธ54อ5")
        assert text2 == "3กธ5405"
        assert valid2 is True
        assert bonus2 == 1.5

    def test_correct_plate_text_empty_and_invalid_fallback(self) -> None:
        text, valid, bonus = correct_plate_text("")
        assert text == ""
        assert valid is False
        assert bonus == 0.0

        # Unfixable string remains as-is with fallback bonus 1.0
        text2, valid2, bonus2 = correct_plate_text("999999")
        assert text2 == "999999"
        assert valid2 is False
        assert bonus2 == 1.0


class TestPlateDisplayFormatting:
    """Tests for format_plate_display formatting with space separator."""

    def test_format_plate_display(self) -> None:
        assert format_plate_display("3กธ5415") == "3กธ 5415"
        assert format_plate_display("ฌบ445") == "ฌบ 445"
        assert format_plate_display("ก7375") == "ก 7375"
        assert format_plate_display("") == ""

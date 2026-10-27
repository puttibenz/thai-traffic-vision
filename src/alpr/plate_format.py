"""Module for validating and correcting Thai vehicle license plate formatting.

Phase 3 / Week 11 Core ALPR Grammar & Format Validator (Issue #58 / W11-1).
Provides:
- is_valid_thai_plate: Validates plate against official Thai plate patterns
- correct_plate_text: Trims plate border noise and applies positional heuristic fixes
- format_plate_display: Formats compact plate string for readable presentation (e.g., '3กธ 5415')
"""

from __future__ import annotations

import re

from src.alpr.synth import THAI_CONSONANTS
from src.evaluation.ocr_eval import normalize_plate_text

# Regex patterns for standard 2-consonant and single-consonant auction plates
STANDARD_2CHAR_PATTERN: re.Pattern[str] = re.compile(
    rf"^[1-9]?[{THAI_CONSONANTS}]{{2}}[1-9][0-9]{{0,3}}$"
)
AUCTION_1CHAR_PATTERN: re.Pattern[str] = re.compile(
    rf"^[1-9]?[{THAI_CONSONANTS}]{{1}}[1-9][0-9]{{0,3}}$"
)

# Positional substitution maps for characters commonly confused across OCR fonts
DIGIT_TO_CONSONANT: dict[str, str] = {
    "0": "อ",
    "4": "พ",
    "5": "ร",
    "6": "ธ",
    "7": "ท",
    "8": "ฮ",
}
CONSONANT_TO_DIGIT: dict[str, str] = {
    "อ": "0",
    "ก": "1",
    "พ": "4",
    "ร": "5",
    "ธ": "6",
    "ท": "7",
    "ฮ": "8",
}


def is_valid_thai_plate(text: str, allow_single_consonant: bool = True) -> bool:
    """Validate whether the text matches standard Thai vehicle license plate grammar.

    Args:
        text: Normalized or raw license plate text string.
        allow_single_consonant: If True, allows single-consonant auction plates (e.g., 'ก7375').

    Returns:
        True if string strictly matches the Thai vehicle plate regex, False otherwise.
    """
    if not text:
        return False

    raw_clean = re.sub(r"[\s\-_.,/\\:;*~`'\"|]+", "", text.strip())
    valid_set = set(THAI_CONSONANTS + "0123456789")
    if any(ch not in valid_set for ch in raw_clean):
        return False

    clean = normalize_plate_text(text, keep_only_charset=True)
    if not clean:
        return False

    if STANDARD_2CHAR_PATTERN.match(clean) is not None:
        return True

    if allow_single_consonant and AUCTION_1CHAR_PATTERN.match(clean) is not None:
        return True

    return False


def correct_plate_text(raw_text: str) -> tuple[str, bool, float]:
    """Correct plate text by trimming border noise and fixing positional confusions.

    Pipeline:
    1. Normalization: strip whitespace and characters outside DEC-007 charset.
    2. Border Noise Trimming:
       - Leading noise: trim spurious leading digits when >= 2 digits precede consonants.
       - Trailing noise: trim spurious '1' artifact if number section has >= 5 digits.
       - Leading zero: fix '0' preceding Thai consonant.
    3. Positional Heuristic Correction:
       - Fix digits in consonant slots (e.g. 'ก01234' -> 'กอ1234').
       - Fix consonants in trailing number slots (e.g. '3กธ541ร' -> '3กธ5415').
    4. Format validation bonus calculation
       (1.5 for standard 2-consonant, 1.2 for single, 1.0 fallback).

    Args:
        raw_text: Raw OCR prediction string.

    Returns:
        Tuple of (corrected_compact_text, is_valid_format, format_bonus).
    """
    clean = normalize_plate_text(raw_text, keep_only_charset=True)
    if not clean:
        return ("", False, 0.0)

    # --- Step 2: Border Noise Trimming ---
    # Leading border noise: if >= 2 digits precede Thai consonants (e.g. "13กก5659" -> "3กก5659")
    m_lead = re.match(rf"^([0-9]{{2,}})([{THAI_CONSONANTS}].*)$", clean)
    if m_lead:
        clean = m_lead.group(1)[-1] + m_lead.group(2)

    # Trailing border noise: if number section has >= 5 digits and ends with "1"
    # (e.g. "3กก56591" -> "3กก5659")
    m_trail = re.match(rf"^(.*[{THAI_CONSONANTS}])([0-9]{{5,}})$", clean)
    if m_trail and m_trail.group(2).endswith("1"):
        clean = m_trail.group(1) + m_trail.group(2)[:-1]

    # Leading zero rule: if text starts with "0" preceding a consonant
    if clean.startswith("0") and len(clean) >= 2 and clean[1] in THAI_CONSONANTS:
        if len(clean) >= 3 and clean[2] in THAI_CONSONANTS:
            # e.g. "0กข1234" -> "กข1234"
            clean = clean[1:]
        elif len(clean) >= 3 and clean[2].isdigit():
            # e.g. "0ข1234" -> "อข1234"
            clean = "อ" + clean[1:]

    # --- Step 3: Positional Heuristic Correction ---
    if not is_valid_thai_plate(clean, allow_single_consonant=True) and len(clean) >= 3:
        c_indices = [i for i, ch in enumerate(clean) if ch in THAI_CONSONANTS]
        if c_indices:
            first_c = c_indices[0]
            # Fix digit in consonant slot 1 (e.g. "ก01234" -> "กอ1234")
            if (
                first_c == 0
                and len(clean) >= 4
                and clean[1] in DIGIT_TO_CONSONANT
                and clean[2:].isdigit()
            ):
                clean = clean[0] + DIGIT_TO_CONSONANT[clean[1]] + clean[2:]
            elif (
                first_c == 1
                and len(clean) >= 5
                and clean[2] in DIGIT_TO_CONSONANT
                and clean[3:].isdigit()
            ):
                clean = clean[:2] + DIGIT_TO_CONSONANT[clean[2]] + clean[3:]

            # Refresh consonant indices
            c_indices = [i for i, ch in enumerate(clean) if ch in THAI_CONSONANTS]
            prefix_c_candidates = [i for i in c_indices if i <= 2]
            if prefix_c_candidates:
                last_prefix_c = max(prefix_c_candidates)
                # Fix consonants inside the trailing number section
                if last_prefix_c < len(clean) - 1:
                    prefix_part = clean[: last_prefix_c + 1]
                    num_part = clean[last_prefix_c + 1 :]
                    fixed_num_chars = [CONSONANT_TO_DIGIT.get(ch, ch) for ch in num_part]
                    clean = prefix_part + "".join(fixed_num_chars)

            # Fix leading zero in number section when single consonant was read
            # e.g. "1ก0234" -> "1กอ234"
            if (
                len(clean) >= 4
                and clean[0].isdigit()
                and clean[1] in THAI_CONSONANTS
                and clean[2] == "0"
                and len(clean[3:]) <= 4
                and clean[3:].isdigit()
                and not clean[3:].startswith("0")
            ):
                clean = clean[:2] + "อ" + clean[3:]

    # --- Step 4: Bonus & Validity Assessment ---
    if STANDARD_2CHAR_PATTERN.match(clean) is not None:
        return (clean, True, 1.5)

    if AUCTION_1CHAR_PATTERN.match(clean) is not None:
        return (clean, True, 1.2)

    return (clean, False, 1.0)


def format_plate_display(text: str) -> str:
    """Format compact plate text for human display (e.g. '3กธ5415' -> '3กธ 5415').

    Args:
        text: Raw or compact plate text string.

    Returns:
        Formatted display string with space separating prefix and number parts, or empty string.
    """
    corrected, _, _ = correct_plate_text(text)
    if not corrected:
        return ""

    match = re.match(rf"^([1-9]?[{THAI_CONSONANTS}]{{1,2}})([0-9]+)$", corrected)
    if match:
        return f"{match.group(1)} {match.group(2)}"

    return corrected

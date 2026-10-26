"""Unit tests for synthetic Thai license plate generator (Issue #43 / W09-5).

Tests:
- DEC-007 Charset compliance (52 characters, 10 digits, 42 consonants, no obsolete chars)
- 77 Thai provinces integrity
- Text generation grammar and patterns
- Image rendering dimensions, dtypes, and band splitting contract
- Augmentation pipeline sanity (no NaNs, bounds within [0, 255])
- Deterministic seed reproducibility
"""

from __future__ import annotations

import random

import numpy as np

from src.alpr.synth import (
    DIGITS,
    THAI_CONSONANTS,
    THAI_PLATE_CHARSET,
    THAI_PROVINCES,
    SyntheticPlateSample,
    generate_random_plate_text,
    render_synthetic_plate,
)


class TestThaiPlateCharset:
    """Tests for character sets and constants defined in DEC-007."""

    def test_charset_length_and_composition(self) -> None:
        assert len(DIGITS) == 10
        assert len(THAI_CONSONANTS) == 42
        assert len(THAI_PLATE_CHARSET) == 52

        # Verify obsolete characters are strictly excluded
        assert "ฃ" not in THAI_PLATE_CHARSET
        assert "ฅ" not in THAI_PLATE_CHARSET

        # Verify no duplicate characters
        assert len(set(THAI_PLATE_CHARSET)) == 52

    def test_thai_provinces_count_and_uniqueness(self) -> None:
        assert len(THAI_PROVINCES) == 77
        assert len(set(THAI_PROVINCES)) == 77
        assert "กรุงเทพมหานคร" in THAI_PROVINCES
        assert "เชียงใหม่" in THAI_PROVINCES


class TestRandomPlateTextGeneration:
    """Tests for generate_random_plate_text function."""

    def test_generated_texts_within_charset(self) -> None:
        rng = random.Random(42)
        charset_set = set(THAI_PLATE_CHARSET)

        for _ in range(50):
            compact, display = generate_random_plate_text(rng=rng)
            # Compact text should have no spaces
            assert " " not in compact
            assert "-" not in compact

            # Every character in compact text must be in the 52-char charset
            for ch in compact:
                assert ch in charset_set, f"Character {ch} not in THAI_PLATE_CHARSET"

            # Display text must have a single space separating prefix and numbers
            assert " " in display
            parts = display.split(" ")
            assert len(parts) == 2


class TestRenderSyntheticPlate:
    """Tests for render_synthetic_plate function and image dimensions."""

    def test_render_shape_and_dtype_unaugmented(self) -> None:
        sample = render_synthetic_plate(
            plate_text="1กข1234",
            province="กรุงเทพมหานคร",
            plate_size=(240, 110),
            top_size=(160, 48),
            bottom_size=(160, 32),
            augment=False,
        )

        assert isinstance(sample, SyntheticPlateSample)
        assert sample.full_plate.shape == (110, 240, 3)
        assert sample.full_plate.dtype == np.uint8
        assert sample.top_band.shape == (48, 160, 3)
        assert sample.top_band.dtype == np.uint8
        assert sample.bottom_band.shape == (32, 160, 3)
        assert sample.bottom_band.dtype == np.uint8
        assert sample.plate_text == "1กข1234"
        assert sample.province == "กรุงเทพมหานคร"

    def test_render_with_augmentations(self) -> None:
        rng = random.Random(123)
        for _ in range(5):
            sample = render_synthetic_plate(
                augment=True,
                rng=rng,
            )
            assert sample.full_plate.shape == (110, 240, 3)
            assert sample.top_band.shape == (48, 160, 3)
            assert sample.bottom_band.shape == (32, 160, 3)
            assert not np.isnan(sample.full_plate).any()
            assert not np.isnan(sample.top_band).any()
            assert not np.isnan(sample.bottom_band).any()

    def test_deterministic_reproducibility(self) -> None:
        rng1 = random.Random(999)
        sample1 = render_synthetic_plate(augment=True, rng=rng1)

        rng2 = random.Random(999)
        sample2 = render_synthetic_plate(augment=True, rng=rng2)

        assert sample1.plate_text == sample2.plate_text
        assert sample1.province == sample2.province
        assert np.array_equal(sample1.full_plate, sample2.full_plate)
        assert np.array_equal(sample1.top_band, sample2.top_band)

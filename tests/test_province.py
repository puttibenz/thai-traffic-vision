"""Unit tests for Thai province matching and classification contracts.

Phase 3 / Week 10 Parity & Edge-case Tests (Issue #50 / W10-5).
Tests:
1. Happy Path: Exact match, abbreviations ('กทม', 'โคราช'), fuzzy typo, logits decoding.
2. Edge Cases: Empty strings, whitespace only, 1D vs 2D logits tensor/array.
3. Boundary & Error Cases: Invalid logits class count (!= 77), wrong CNN input shapes.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.alpr.province import ProvinceClassifier, match_thai_province
from src.alpr.synth import THAI_PROVINCES

# -------------------------------------------------------------------------
# 1. Happy Path Tests
# -------------------------------------------------------------------------

def test_match_thai_province_exact_string() -> None:
    """Test exact match on canonical Thai province name."""
    prov, conf = match_thai_province("กรุงเทพมหานคร")
    assert prov == "กรุงเทพมหานคร"
    assert conf == 1.0


def test_match_thai_province_abbreviation() -> None:
    """Test resolution of standard colloquial abbreviations."""
    prov, conf = match_thai_province("กทม.")
    assert prov == "กรุงเทพมหานคร"
    assert conf == 1.0

    prov2, conf2 = match_thai_province("โคราช")
    assert prov2 == "นครราชสีมา"
    assert conf2 == 1.0


def test_match_thai_province_fuzzy_typo() -> None:
    """Test fuzzy match on minor OCR typo."""
    # Missing vowel: 'กรงเทพมหานคร' -> 'กรุงเทพมหานคร'
    prov, conf = match_thai_province("กรงเทพมหานคร")
    assert prov == "กรุงเทพมหานคร"
    assert conf >= 0.85


def test_match_thai_province_logits_tensor() -> None:
    """Test province prediction from 77-class logits tensor."""
    # Target: 'ชลบุรี' (index in THAI_PROVINCES)
    target_idx = THAI_PROVINCES.index("ชลบุรี")
    logits = torch.full((77,), -10.0, dtype=torch.float32)
    logits[target_idx] = 10.0

    prov, conf = match_thai_province(logits)
    assert prov == "ชลบุรี"
    assert conf >= 0.99


def test_province_classifier_forward_pass() -> None:
    """Test ProvinceClassifier forward pass with shape (B, 1, 32, 160) -> (B, 77)."""
    model = ProvinceClassifier(num_provinces=77, in_channels=1, hidden_channels=256)
    x = torch.rand((2, 1, 32, 160), dtype=torch.float32)

    logits = model(x)
    assert logits.shape == (2, 77)
    assert logits.dtype == torch.float32


# -------------------------------------------------------------------------
# 2. Edge Case Tests
# -------------------------------------------------------------------------

def test_match_thai_province_empty_string() -> None:
    """Test empty string and whitespace-only inputs return empty tuple."""
    assert match_thai_province("") == ("", 0.0)
    assert match_thai_province("   ") == ("", 0.0)


def test_match_thai_province_numpy_logits() -> None:
    """Test 1D and 2D numpy arrays with logits."""
    target_idx = THAI_PROVINCES.index("เชียงใหม่")
    logits_1d = np.full((77,), -5.0, dtype=np.float32)
    logits_1d[target_idx] = 5.0

    prov, conf = match_thai_province(logits_1d)
    assert prov == "เชียงใหม่"
    assert conf >= 0.99

    # 2D shape (1, 77)
    logits_2d = logits_1d.reshape(1, 77)
    prov2, conf2 = match_thai_province(logits_2d)
    assert prov2 == "เชียงใหม่"


# -------------------------------------------------------------------------
# 3. Boundary & Error Cases
# -------------------------------------------------------------------------

def test_match_thai_province_invalid_logits_size_raises() -> None:
    """Test that logits with wrong number of classes (!= 77) raises ValueError."""
    with pytest.raises(ValueError, match="77"):
        match_thai_province(torch.zeros((50,)))


def test_province_classifier_invalid_shape_raises() -> None:
    """Test that invalid tensor dimensions to ProvinceClassifier raise ValueError."""
    model = ProvinceClassifier(num_provinces=77)

    # Wrong height (48 instead of 32)
    with pytest.raises(ValueError, match="height"):
        model(torch.rand((1, 1, 48, 160)))

    # Wrong channels (3 instead of 1)
    with pytest.raises(ValueError, match="channels"):
        model(torch.rand((1, 3, 32, 160)))

    # Wrong width (< 16)
    with pytest.raises(ValueError, match="width"):
        model(torch.rand((1, 1, 32, 8)))

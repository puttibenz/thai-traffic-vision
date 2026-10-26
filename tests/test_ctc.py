"""Unit tests for CTC encoding and greedy decoding contracts.

Phase 3 / Week 10 Parity & Edge-case Tests (Issue #50 / W10-5).
Tests:
1. Happy Path: Encoding and decoding of valid plate sequences, character repeats with blank.
2. Edge Cases: Empty batches, all-blank sequences, single repeat without blank delimiter.
3. Boundary & Error Cases: Invalid dimensions, class mismatch, blank_idx out of bounds.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.alpr.ctc import (
    ctc_greedy_decode,
    ctc_greedy_decode_with_conf,
    encode_text_batch,
)
from src.alpr.synth import THAI_PLATE_CHARSET

# -------------------------------------------------------------------------
# 1. Happy Path Tests
# -------------------------------------------------------------------------

def test_encode_text_batch_happy_path() -> None:
    """Test encoding known plate strings into 1D CTC targets."""
    # '1กข1234': '1' is idx 2, 'ก' is idx 11, etc. (1-based, 0 is blank)
    texts = ["1กข1234", "9988"]
    targets, lengths = encode_text_batch(texts, charset=THAI_PLATE_CHARSET)

    assert isinstance(targets, torch.Tensor)
    assert isinstance(lengths, torch.Tensor)
    assert targets.dtype == torch.int64
    assert lengths.dtype == torch.int64

    assert lengths.tolist() == [7, 4]
    assert targets.shape == (11,)
    # Verify all targets are within valid 1-based class range [1, len(charset)]
    assert (targets >= 1).all()
    assert (targets <= len(THAI_PLATE_CHARSET)).all()


def test_ctc_greedy_decode_happy_path() -> None:
    """Test decoding synthetic log-probability tensor into expected text."""
    # Setup: T=7, B=1, C=53 (charset len 52 + 1 blank)
    # Charset: index 1='0', index 2='1', index 3='2', ...
    # Target string: "01" with repeated tokens and blanks:
    # Timesteps: [blank, '0', '0', blank, '1', '1', blank] -> indices [0, 1, 1, 0, 2, 2, 0]
    t_steps = 7
    batch_size = 1
    num_classes = len(THAI_PLATE_CHARSET) + 1  # 53

    log_probs = np.full((t_steps, batch_size, num_classes), -10.0, dtype=np.float32)
    expected_indices = [0, 1, 1, 0, 2, 2, 0]
    for t, idx in enumerate(expected_indices):
        log_probs[t, 0, idx] = 0.0  # Max probability

    decoded = ctc_greedy_decode(log_probs, charset=THAI_PLATE_CHARSET, blank_idx=0)
    assert len(decoded) == 1
    assert decoded[0] == f"{THAI_PLATE_CHARSET[0]}{THAI_PLATE_CHARSET[1]}"  # "01"


def test_ctc_greedy_decode_repeated_chars_with_blank() -> None:
    """Test that consecutive identical characters separated by blank are preserved."""
    # Sequence: ['9', '9', blank, '9', '9'] -> index corresponding to '9'
    idx_nine = THAI_PLATE_CHARSET.index("9") + 1
    indices = [idx_nine, idx_nine, 0, idx_nine, idx_nine]

    t_steps = len(indices)
    log_probs = torch.full((t_steps, 1, 53), -20.0, dtype=torch.float32)
    for t, idx in enumerate(indices):
        log_probs[t, 0, idx] = 0.0

    decoded = ctc_greedy_decode(log_probs, charset=THAI_PLATE_CHARSET)
    assert decoded == ["99"]


def test_ctc_greedy_decode_with_conf_happy_path() -> None:
    """Test greedy decode with confidence scores."""
    idx_one = THAI_PLATE_CHARSET.index("1") + 1
    indices = [0, idx_one, idx_one, 0]

    log_probs = torch.full((len(indices), 1, 53), -10.0, dtype=torch.float32)
    for t, idx in enumerate(indices):
        log_probs[t, 0, idx] = 0.0

    results = ctc_greedy_decode_with_conf(log_probs, charset=THAI_PLATE_CHARSET)
    assert len(results) == 1
    text, conf = results[0]
    assert text == "1"
    assert 0.9 <= conf <= 1.0


# -------------------------------------------------------------------------
# 2. Edge Case Tests
# -------------------------------------------------------------------------

def test_ctc_greedy_decode_all_blanks() -> None:
    """Test prediction where every timestep is blank (empty plate prediction)."""
    log_probs = torch.full((10, 2, 53), -15.0, dtype=torch.float32)
    log_probs[:, :, 0] = 0.0  # All blanks

    decoded = ctc_greedy_decode(log_probs, charset=THAI_PLATE_CHARSET)
    assert decoded == ["", ""]

    results_conf = ctc_greedy_decode_with_conf(log_probs, charset=THAI_PLATE_CHARSET)
    assert results_conf == [("", 0.0), ("", 0.0)]


def test_ctc_greedy_decode_single_repeat_without_blank() -> None:
    """Test that consecutive identical tokens without blank collapse to a single character."""
    # ['9', '9', '9'] -> "9" (wide character spanning multiple columns)
    idx_nine = THAI_PLATE_CHARSET.index("9") + 1
    indices = [idx_nine, idx_nine, idx_nine]

    log_probs = torch.full((len(indices), 1, 53), -10.0, dtype=torch.float32)
    for t, idx in enumerate(indices):
        log_probs[t, 0, idx] = 0.0

    decoded = ctc_greedy_decode(log_probs, charset=THAI_PLATE_CHARSET)
    assert decoded == ["9"]


def test_ctc_greedy_decode_empty_batch() -> None:
    """Test decoding an empty batch (B = 0)."""
    log_probs = torch.zeros((10, 0, 53), dtype=torch.float32)
    decoded = ctc_greedy_decode(log_probs, charset=THAI_PLATE_CHARSET)
    assert decoded == []


# -------------------------------------------------------------------------
# 3. Boundary & Error Cases
# -------------------------------------------------------------------------

def test_encode_text_batch_empty_raises() -> None:
    """Test that passing an empty list to encode_text_batch raises ValueError."""
    with pytest.raises(ValueError, match="empty"):
        encode_text_batch([])


def test_ctc_greedy_decode_invalid_ndim_raises() -> None:
    """Test that 2D or 4D log_probs tensor raises ValueError."""
    with pytest.raises(ValueError, match="3D"):
        ctc_greedy_decode(torch.zeros((10, 53)))

    with pytest.raises(ValueError, match="3D"):
        ctc_greedy_decode(torch.zeros((1, 10, 2, 53)))


def test_ctc_greedy_decode_class_mismatch_raises() -> None:
    """Test that class dimension not matching len(charset) + 1 raises ValueError."""
    # Passing C = 40 instead of 53
    with pytest.raises(ValueError, match="classes"):
        ctc_greedy_decode(torch.zeros((10, 1, 40)), charset=THAI_PLATE_CHARSET)


def test_ctc_greedy_decode_blank_idx_out_of_bounds_raises() -> None:
    """Test that invalid blank_idx raises ValueError."""
    with pytest.raises(ValueError, match="blank_idx"):
        ctc_greedy_decode(torch.zeros((10, 1, 53)), blank_idx=99)

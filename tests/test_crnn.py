"""Unit tests for CRNN architecture and preprocessing contracts.

Phase 3 / Week 10 Parity & Edge-case Tests (Issue #50 / W10-5).
Tests:
1. Happy Path: Preprocessing BGR/Grayscale, forward pass (T=40, B, 53), backward gradient.
2. Edge Cases: Batch size 1 (no unwanted squeeze of batch dim), list of variable-sized images.
3. Boundary & Error Cases: Invalid input shapes, wrong channels, empty image inputs.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.alpr.crnn import CRNN, preprocess_plate_band
from src.alpr.synth import THAI_PLATE_CHARSET

# -------------------------------------------------------------------------
# 1. Happy Path Tests
# -------------------------------------------------------------------------

def test_preprocess_plate_band_single_bgr() -> None:
    """Test preprocessing a single OpenCV BGR image into (1, 1, 48, 160) float32."""
    bgr_img = np.random.randint(0, 256, (50, 140, 3), dtype=np.uint8)
    tensor = preprocess_plate_band(bgr_img, target_size=(160, 48))

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 1, 48, 160)
    assert tensor.dtype == torch.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0


def test_preprocess_plate_band_batch_list() -> None:
    """Test preprocessing a list of BGR and Grayscale images into a single batch."""
    img1 = np.ones((48, 160, 3), dtype=np.uint8) * 128
    img2 = np.zeros((40, 150), dtype=np.uint8)
    img3 = np.full((60, 180, 3), 200, dtype=np.uint8)

    tensor = preprocess_plate_band([img1, img2, img3], target_size=(160, 48))
    assert tensor.shape == (3, 1, 48, 160)
    assert tensor.dtype == torch.float32


def test_crnn_forward_and_backward() -> None:
    """Test CRNN forward pass shape (40, B, 53) and backward gradient flow."""
    batch_size = 2
    num_classes = len(THAI_PLATE_CHARSET) + 1  # 53
    model = CRNN(num_classes=num_classes, in_channels=1, hidden_size=256)

    x = torch.rand((batch_size, 1, 48, 160), dtype=torch.float32)
    log_probs = model(x)

    # 1. Verify output shape: (T=40, B=2, C=53)
    assert log_probs.shape == (40, batch_size, num_classes)
    assert log_probs.dtype == torch.float32

    # 2. Verify log_probs values are valid log-probabilities (<= 0.0)
    assert torch.all(log_probs <= 1e-4)

    # 3. Test backward pass and gradient existence
    loss = log_probs.sum()
    loss.backward()

    # Ensure gradients flowed to model parameters
    has_grad = any(p.grad is not None and torch.abs(p.grad).sum() > 0 for p in model.parameters())
    assert has_grad, "Expected non-zero gradients across model parameters"


# -------------------------------------------------------------------------
# 2. Edge Case Tests
# -------------------------------------------------------------------------

def test_crnn_forward_batch_size_one() -> None:
    """Test that batch size 1 is preserved and not squeezed away."""
    model = CRNN(num_classes=53, in_channels=1)
    x = torch.rand((1, 1, 48, 160), dtype=torch.float32)

    log_probs = model(x)
    assert log_probs.shape == (40, 1, 53)


def test_preprocess_plate_band_grayscale_input() -> None:
    """Test preprocessing already grayscale 2D array."""
    gray_img = np.ones((48, 160), dtype=np.uint8) * 255
    tensor = preprocess_plate_band(gray_img)

    assert tensor.shape == (1, 1, 48, 160)
    assert torch.allclose(tensor, torch.tensor(1.0, dtype=torch.float32))


def test_preprocess_plate_band_float_input() -> None:
    """Test preprocessing float32 input handles both [0.0, 1.0] and [0.0, 255.0] ranges."""
    float_img = np.full((48, 160), 0.75, dtype=np.float32)
    tensor = preprocess_plate_band(float_img)

    assert tensor.shape == (1, 1, 48, 160)
    assert np.isclose(float(tensor.mean()), 0.75, atol=1e-3)

    # Also test float32 in [0.0, 255.0] scale
    float_255 = np.full((48, 160), 127.5, dtype=np.float32)
    tensor_255 = preprocess_plate_band(float_255)
    assert np.isclose(float(tensor_255.mean()), 0.5, atol=1e-3)


# -------------------------------------------------------------------------
# 3. Boundary & Error Cases
# -------------------------------------------------------------------------

def test_preprocess_plate_band_empty_raises() -> None:
    """Test that empty image or list raises ValueError."""
    with pytest.raises(ValueError, match="empty"):
        preprocess_plate_band([])

    with pytest.raises(ValueError, match="zero size"):
        preprocess_plate_band(np.zeros((0, 0, 3), dtype=np.uint8))


def test_crnn_invalid_shape_raises() -> None:
    """Test that passing invalid tensor dimensions to CRNN raises ValueError."""
    model = CRNN(num_classes=53)

    # 3D tensor instead of 4D
    with pytest.raises(ValueError, match="4D"):
        model(torch.rand((1, 48, 160)))

    # Wrong channels (3 channels instead of 1)
    with pytest.raises(ValueError, match="channels"):
        model(torch.rand((2, 3, 48, 160)))

    # Wrong height (64 instead of 48)
    with pytest.raises(ValueError, match="height"):
        model(torch.rand((2, 1, 64, 160)))

    # Wrong width (< 16)
    with pytest.raises(ValueError, match="width"):
        model(torch.rand((2, 1, 48, 8)))

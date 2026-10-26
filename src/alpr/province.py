"""Thai province matching and classification for license plate bottom band.

Phase 3 / Week 10 Core Province Recognition (Issue #48 / W10-3).
Features:
- match_thai_province: Decoupled dispatcher handling both raw text (Levenshtein + abbreviations)
  and classifier logits/tensors (77 classes per DEC-007)
- ProvinceClassifier: Lightweight CNN architecture for bottom-band images (B, 1, 32, 160)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.alpr.synth import THAI_PROVINCES
from src.evaluation.ocr_eval import (
    levenshtein_distance,
    normalize_province_text,
)


class ProvinceClassifier(nn.Module):
    """Lightweight 77-Class CNN Classifier for Thai license plate bottom band (160x32 px).

    Architecture Contracts:
    - Input: Tensor of shape (B, 1, 32, 160) float32 in range [0.0, 1.0]
    - Convolutional Backbone: 4 Conv-BN-ReLU stages with progressive downsampling
    - Pooling: AdaptiveAvgPool2d((1, 1))
    - Linear Head: Output logits of shape (B, num_provinces) float32
    """

    def __init__(
        self,
        num_provinces: int = len(THAI_PROVINCES),  # Exactly 77
        in_channels: int = 1,
        hidden_channels: int = 256,
    ) -> None:
        """Initialize the ProvinceClassifier network layers.

        Args:
            num_provinces: Number of candidate provinces (default 77 per DEC-007).
            in_channels: Input channels (default 1 for grayscale).
            hidden_channels: Dimension of final convolutional feature map (default 256).
        """
        super().__init__()
        self.num_provinces = num_provinces
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels

        # Stage 1: (B, 1, 32, 160) -> (B, 32, 16, 80)
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Stage 2: (B, 32, 16, 80) -> (B, 64, 8, 40)
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Stage 3: (B, 64, 8, 40) -> (B, 128, 4, 20)
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Stage 4: (B, 128, 4, 20) -> (B, hidden_channels, 4, 20)
        self.stage4 = nn.Sequential(
            nn.Conv2d(128, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(hidden_channels, num_provinces)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through CNN classifier.

        Args:
            x: Input tensor of shape (B, 1, 32, 160) float32.

        Returns:
            logits: Output tensor of shape (B, num_provinces) float32.

        Raises:
            ValueError: If input tensor is not 4D (B, 1, 32, 160), channels != 1,
                or height != 32.
        """
        if x.ndim != 4:
            raise ValueError(f"Input must be 4D tensor (B, C, H, W), got {x.ndim}D")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[1]}")
        if x.shape[2] != 32:
            raise ValueError(f"Expected input height 32, got {x.shape[2]}")
        if x.shape[3] < 16:
            raise ValueError(f"Expected input width >= 16, got {x.shape[3]}")

        out = self.stage1(x)
        out = self.stage2(out)
        out = self.stage3(out)
        out = self.stage4(out)
        out = self.pool(out)
        out = torch.flatten(out, 1)
        logits = self.fc(out)
        return logits


def match_thai_province(
    raw_text_or_logits: str | np.ndarray | torch.Tensor,
    candidates: tuple[str, ...] = THAI_PROVINCES,
) -> tuple[str, float]:
    """Match Thai province from OCR text prediction or classifier logits against 77 provinces.

    Dispatching Behavior:
    1. Text Mode (str):
       - Normalizes input string (removes noise, expands common abbreviations like 'กทม')
       - Matches against 77 candidates via normalized Levenshtein similarity:
         score = 1.0 - (edit_dist / max(len(query), len(cand)))
       - Returns (best_matching_province, confidence_score) where confidence is in [0.0, 1.0].
       - If string is empty, returns ("", 0.0).

    2. Logits Mode (np.ndarray or torch.Tensor):
       - Computes softmax probabilities over 77 classes.
       - Returns (candidates[argmax], float(max_prob)).

    Args:
        raw_text_or_logits: Raw OCR prediction string OR model logits (1D (77,) or 2D (1, 77)).
        candidates: Sequence of 77 valid Thai province strings per DEC-007.

    Returns:
        Tuple of (matched_province_name, confidence_score [0.0, 1.0]).

    Raises:
        ValueError: If logits array/tensor does not have 77 classes or has invalid dimensions.
    """
    if isinstance(raw_text_or_logits, str):
        clean_text = raw_text_or_logits.strip()
        if not clean_text:
            return ("", 0.0)

        normalized = normalize_province_text(clean_text)
        if not normalized:
            return ("", 0.0)

        # Direct match or exact abbreviation expansion
        if normalized in candidates:
            return (normalized, 1.0)

        # Fuzzy matching against 77 candidates
        best_cand = candidates[0]
        min_dist = float("inf")

        for cand in candidates:
            dist = levenshtein_distance(normalized, cand)
            if dist < min_dist:
                min_dist = dist
                best_cand = cand
                if dist == 0:
                    break

        max_len = max(len(normalized), len(best_cand), 1)
        similarity = max(0.0, 1.0 - (min_dist / max_len))
        return (best_cand, round(float(similarity), 4))

    if isinstance(raw_text_or_logits, (torch.Tensor, np.ndarray)):
        if isinstance(raw_text_or_logits, torch.Tensor):
            arr = raw_text_or_logits.detach().cpu().numpy()
        else:
            arr = np.asarray(raw_text_or_logits, dtype=np.float32)

        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr.reshape(-1)

        if arr.ndim != 1 or arr.shape[0] != len(candidates):
            raise ValueError(
                f"Expected logits array with {len(candidates)} classes, got shape {arr.shape}"
            )

        # Compute softmax probabilities
        shifted = arr - np.max(arr)
        exp_arr = np.exp(shifted)
        probs = exp_arr / np.sum(exp_arr)

        best_idx = int(np.argmax(probs))
        return (candidates[best_idx], round(float(probs[best_idx]), 4))

    raise ValueError(f"Unsupported input type for province matching: {type(raw_text_or_logits)}")

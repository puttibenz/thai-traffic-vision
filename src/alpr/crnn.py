"""CRNN PyTorch model architecture for Thai license plate sequence recognition.

Phase 3 / Week 10 Core Sequence Recognition Model (Issue #47 / W10-2).
Features:
- preprocess_plate_band: Preprocesses OpenCV BGR/Grayscale uint8 into (B, 1, 48, 160)
  float32 normalized to [0.0, 1.0]
- CRNN: 5-stage CNN backbone + Map-to-Sequence + 2-layer BiLSTM + Linear (num_classes = 53)
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.alpr.synth import THAI_PLATE_CHARSET


def preprocess_plate_band(
    images: np.ndarray | list[np.ndarray],
    target_size: tuple[int, int] = (160, 48),
) -> torch.Tensor:
    """Preprocess single or batch of license plate top-band images for CRNN.

    Processing:
    1. Grayscale conversion: BGR (H, W, 3) -> Grayscale (H, W) if 3-channel
    2. Resize to target_size (width, height) using bilinear interpolation (default 160x48)
    3. Normalization: uint8 [0, 255] -> float32 [0.0, 1.0]
    4. Tensor shape: (B, 1, H, W) float32

    Args:
        images: Single image as np.ndarray (H, W, 3) or (H, W) uint8,
            or list of np.ndarray images.
        target_size: Desired (width, height) in pixels. Defaults to (160, 48).

    Returns:
        torch.Tensor of shape (B, 1, 48, 160) and dtype torch.float32 in range [0.0, 1.0].

    Raises:
        ValueError: If images is empty, has zero size, or invalid dimensions.
    """
    if isinstance(images, list):
        if len(images) == 0:
            raise ValueError("images list cannot be empty")
        img_list = images
    elif isinstance(images, np.ndarray):
        img_list = [images]
    else:
        raise ValueError(f"Expected np.ndarray or list of np.ndarray, got {type(images)}")

    processed_tensors: list[torch.Tensor] = []
    target_w, target_h = target_size

    for img in img_list:
        if img is None or img.size == 0 or img.shape[0] == 0 or img.shape[1] == 0:
            raise ValueError("Input image has zero size")

        if img.ndim == 3:
            if img.shape[2] == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            elif img.shape[2] == 1:
                gray = img.squeeze(2)
            else:
                raise ValueError(f"Invalid number of channels: {img.shape[2]}")
        elif img.ndim == 2:
            gray = img
        else:
            raise ValueError(f"Invalid image dimensions: {img.ndim}D")

        # Resize to (W, H)
        if gray.shape[0] != target_h or gray.shape[1] != target_w:
            resized = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = gray

        # Normalize to float32 [0.0, 1.0]
        float_arr = resized.astype(np.float32)
        if np.issubdtype(resized.dtype, np.floating) and float(float_arr.max()) <= 1.5:
            norm = np.clip(float_arr, 0.0, 1.0)
        else:
            norm = np.clip(float_arr / 255.0, 0.0, 1.0)
        # Add channel dim: (1, H, W)
        t = torch.from_numpy(norm).unsqueeze(0)
        processed_tensors.append(t)

    # Stack into batch (B, 1, H, W)
    batch = torch.stack(processed_tensors, dim=0)
    return batch


class CRNN(nn.Module):
    """Convolutional Recurrent Neural Network for Thai license plate recognition.

    Architecture Contracts:
    - Input: Tensor of shape (B, 1, 48, 160) float32
    - CNN Backbone: 5 Convolutional stages with asymmetric pooling reducing height 48 -> 1
      and downsampling width 160 -> 40 time-steps (T = 40).
    - Map-to-Sequence: Reshapes (B, 512, 1, 40) -> (40, B, 512)
    - Recurrent Layers: 2-layer Bidirectional LSTM (hidden_size = 256 -> 512 bidirectional)
    - Transcription Head: Linear projection (512 -> num_classes) followed by Log-Softmax
    - Output: Log-probabilities of shape (T=40, B, num_classes) float32 ready for CTCLoss.
    """

    def __init__(
        self,
        num_classes: int = len(THAI_PLATE_CHARSET) + 1,  # 53 classes (52 chars + 1 blank)
        in_channels: int = 1,
        hidden_size: int = 256,
    ) -> None:
        """Initialize the CRNN model layers.

        Args:
            num_classes: Total number of output classes including CTC blank (default 53).
            in_channels: Number of input image channels (default 1 for grayscale).
            hidden_size: Number of features in BiLSTM hidden state (default 256).
        """
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.hidden_size = hidden_size

        # CNN Backbone: 5 stages of Conv-BN-ReLU + Asymmetric MaxPool
        # Input: (B, 1, 48, 160)
        # Stage 1: Conv(1, 64) -> MaxPool((2, 2)) => (B, 64, 24, 80)
        # Stage 2: Conv(64, 128) -> MaxPool((2, 2)) => (B, 128, 12, 40)
        # Stage 3: Conv(128, 256) -> Conv(256, 256) -> MaxPool((2, 1)) => (B, 256, 6, 40)
        # Stage 4: Conv(256, 512) -> MaxPool((2, 1)) => (B, 512, 3, 40)
        # Stage 5: Conv(512, 512, kernel=(3, 3), pad=(0, 1)) => (B, 512, 1, 40)
        self.cnn = nn.Sequential(
            # Stage 1
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            # Stage 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            # Stage 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Stage 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Stage 5 (collapses height 3 -> 1)
            nn.Conv2d(512, 512, kernel_size=(3, 3), stride=1, padding=(0, 1)),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # 2-layer Bidirectional LSTM
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=0.2,
        )

        # Linear projection to classes
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through CNN, BiLSTM, and Linear transcription head.

        Args:
            x: Input tensor of shape (B, 1, 48, 160) float32 in range [0.0, 1.0].

        Returns:
            log_probs: Tensor of shape (40, B, num_classes) float32 containing
                log-probabilities normalized across class dimension via log_softmax.

        Raises:
            ValueError: If input tensor x is not 4D (B, 1, 48, 160), if channels != in_channels,
                or if height != 48.
        """
        if x.ndim != 4:
            raise ValueError(f"Input must be 4D tensor (B, C, H, W), got {x.ndim}D")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[1]}")
        if x.shape[2] != 48:
            raise ValueError(f"Expected input height 48, got {x.shape[2]}")
        if x.shape[3] < 16:
            raise ValueError(f"Expected input width >= 16, got {x.shape[3]}")

        # 1. CNN feature extraction: (B, 1, 48, 160) -> (B, 512, 1, 40)
        conv_out = self.cnn(x)

        # 2. Map-to-sequence: squeeze height dimension and permute to (T, B, C)
        # Note: Use squeeze(2) to avoid squeezing batch dimension when B=1!
        features = conv_out.squeeze(2)  # (B, 512, 40)
        seq = features.permute(2, 0, 1)  # (40, B, 512)

        # 3. Recurrent layers: (40, B, 512) -> (40, B, 512)
        recurrent, _ = self.rnn(seq)

        # 4. Transcription head: (40, B, 512) -> (40, B, num_classes)
        logits = self.fc(recurrent)

        # 5. Log-softmax over class dimension
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs

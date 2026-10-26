"""CTC decoding and encoding utilities for Thai ALPR sequence recognition.

Phase 3 / Week 10 Core Sequence Recognition (Issue #46 / W10-1).
Provides:
- encode_text_batch: Encode text strings into targets for torch.nn.CTCLoss
- ctc_greedy_decode: Best-path greedy decoding from (T, B, C) log-probabilities
- ctc_greedy_decode_with_conf: Greedy decoding with token-level confidence scores
"""

from __future__ import annotations

import numpy as np
import torch

from src.alpr.synth import THAI_PLATE_CHARSET


def encode_text_batch(
    texts: list[str],
    charset: str = THAI_PLATE_CHARSET,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a batch of plate text strings into 1D integer targets for torch.nn.CTCLoss.

    Indices are 1-based (1 to len(charset)), reserving index 0 for CTC <blank>.
    Characters not in charset are filtered out via normalization.

    Args:
        texts: List of license plate text strings (length B).
        charset: Ordered valid character set string (length 52 per DEC-007).

    Returns:
        targets: 1D torch.Tensor of dtype torch.int64 and shape (sum(L_i),).
        target_lengths: 1D torch.Tensor of dtype torch.int64 and shape (B,).

    Raises:
        ValueError: If texts list is empty.
    """
    if len(texts) == 0:
        raise ValueError("texts list cannot be empty")

    char_to_idx = {ch: idx + 1 for idx, ch in enumerate(charset)}

    encoded_list: list[int] = []
    lengths_list: list[int] = []

    for text in texts:
        seq = [char_to_idx[ch] for ch in text if ch in char_to_idx]
        encoded_list.extend(seq)
        lengths_list.append(len(seq))

    targets = torch.tensor(encoded_list, dtype=torch.int64)
    target_lengths = torch.tensor(lengths_list, dtype=torch.int64)
    return targets, target_lengths


def ctc_greedy_decode(
    log_probs: torch.Tensor | np.ndarray,
    charset: str = THAI_PLATE_CHARSET,
    blank_idx: int = 0,
) -> list[str]:
    """Decode sequence log-probabilities into text strings using CTC Greedy Decoding.

    Decoding Algorithm:
    1. Argmax across class dimension: y_hat = argmax(log_probs, dim=-1) -> shape (T, B)
    2. Collapse consecutive identical tokens: [c, c, blank, c] -> [c, blank, c]
    3. Remove CTC blank tokens (index == blank_idx)
    4. Map remaining indices to characters: idx -> charset[idx - 1] (when blank_idx == 0)

    Args:
        log_probs: Input log-probabilities of shape (T, B, C) float32,
            where T is sequence length, B is batch size, and C = len(charset) + 1.
        charset: Character set string containing non-blank characters (length 52).
        blank_idx: Index of CTC blank token (default 0).

    Returns:
        List of decoded text strings (length B).

    Raises:
        ValueError: If log_probs is not 3D (T, B, C), if C != len(charset) + 1,
            or if blank_idx is outside [0, C - 1].
    """
    if log_probs.ndim != 3:
        raise ValueError(f"log_probs must be 3D tensor of shape (T, B, C), got {log_probs.ndim}D")

    _, batch_size, num_classes = log_probs.shape
    expected_classes = len(charset) + 1
    if num_classes != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} classes (len(charset) + 1), got {num_classes}"
        )

    if not (0 <= blank_idx < num_classes):
        raise ValueError(f"blank_idx {blank_idx} is out of bounds [0, {num_classes - 1}]")

    if batch_size == 0:
        return []

    if isinstance(log_probs, torch.Tensor):
        best_indices = torch.argmax(log_probs, dim=-1).detach().cpu().numpy()
    else:
        best_indices = np.argmax(log_probs, axis=-1)

    # Build index to character mapping
    idx_to_char: dict[int, str] = {}
    for i, ch in enumerate(charset):
        idx = i if i < blank_idx else i + 1
        idx_to_char[idx] = ch

    decoded_strings: list[str] = []
    for b in range(batch_size):
        seq = best_indices[:, b]
        collapsed: list[int] = []
        for t, token in enumerate(seq):
            if t == 0 or token != seq[t - 1]:
                collapsed.append(int(token))

        chars = [idx_to_char[tok] for tok in collapsed if tok != blank_idx and tok in idx_to_char]
        decoded_strings.append("".join(chars))

    return decoded_strings


def ctc_greedy_decode_with_conf(
    log_probs: torch.Tensor | np.ndarray,
    charset: str = THAI_PLATE_CHARSET,
    blank_idx: int = 0,
) -> list[tuple[str, float]]:
    """Decode sequence log-probabilities into text strings with sequence confidence scores.

    Computes the arithmetic mean of probabilities of non-blank decoded tokens.

    Args:
        log_probs: Input log-probabilities of shape (T, B, C) float32.
        charset: Character set string (length 52).
        blank_idx: Index of CTC blank token (default 0).

    Returns:
        List of (decoded_text, confidence) tuples of length B,
        where confidence is a float in [0.0, 1.0]. Returns ("", 0.0) for blank-only predictions.

    Raises:
        ValueError: If log_probs is not 3D (T, B, C), if C != len(charset) + 1,
            or if blank_idx is outside [0, C - 1].
    """
    if log_probs.ndim != 3:
        raise ValueError(f"log_probs must be 3D tensor of shape (T, B, C), got {log_probs.ndim}D")

    _, batch_size, num_classes = log_probs.shape
    expected_classes = len(charset) + 1
    if num_classes != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} classes (len(charset) + 1), got {num_classes}"
        )

    if not (0 <= blank_idx < num_classes):
        raise ValueError(f"blank_idx {blank_idx} is out of bounds [0, {num_classes - 1}]")

    if batch_size == 0:
        return []

    # Convert to numpy for consistent handling
    if isinstance(log_probs, torch.Tensor):
        lp_arr = log_probs.detach().cpu().numpy()
    else:
        lp_arr = np.asarray(log_probs, dtype=np.float32)

    # Numerically stable softmax to obtain normalized probabilities
    max_lp = np.max(lp_arr, axis=-1, keepdims=True)
    exp_lp = np.exp(lp_arr - max_lp)
    probs = exp_lp / np.sum(exp_lp, axis=-1, keepdims=True)

    best_indices = np.argmax(probs, axis=-1)
    best_probs = np.take_along_axis(probs, best_indices[..., np.newaxis], axis=-1).squeeze(-1)

    idx_to_char: dict[int, str] = {}
    for i, ch in enumerate(charset):
        idx = i if i < blank_idx else i + 1
        idx_to_char[idx] = ch

    results: list[tuple[str, float]] = []
    for b in range(batch_size):
        seq = best_indices[:, b]
        p_seq = best_probs[:, b]

        chars: list[str] = []
        token_confs: list[float] = []

        curr_token = None
        curr_probs: list[float] = []

        for t, token in enumerate(seq):
            tok = int(token)
            if t == 0:
                curr_token = tok
                curr_probs = [float(p_seq[t])]
            elif tok == curr_token:
                curr_probs.append(float(p_seq[t]))
            else:
                # Flush previous run using max confidence across contiguous emission
                if curr_token != blank_idx and curr_token in idx_to_char:
                    chars.append(idx_to_char[curr_token])
                    token_confs.append(float(np.max(curr_probs)))
                curr_token = tok
                curr_probs = [float(p_seq[t])]

        # Flush final run
        if curr_token is not None and curr_token != blank_idx and curr_token in idx_to_char:
            chars.append(idx_to_char[curr_token])
            token_confs.append(float(np.max(curr_probs)))

        if not chars:
            results.append(("", 0.0))
        else:
            mean_conf = float(np.mean(token_confs))
            results.append(("".join(chars), round(mean_conf, 4)))

    return results

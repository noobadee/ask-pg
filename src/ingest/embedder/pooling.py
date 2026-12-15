"""Pooling for Qwen3-Embedding: last-token pooling followed by L2 normalization."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    """Take the hidden state of the final real token of each sequence.

    Handles both left- and right-padded batches.

    Args:
        last_hidden_states: Tensor of shape ``(batch, seq_len, hidden)``.
        attention_mask: Tensor of shape ``(batch, seq_len)``; 1 for real tokens.

    Returns:
        Tensor of shape ``(batch, hidden)``.
    """
    left_padded = bool(attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padded:
        return last_hidden_states[:, -1]
    last_positions = attention_mask.sum(dim=1) - 1
    rows = torch.arange(last_hidden_states.shape[0], device=last_hidden_states.device)
    return last_hidden_states[rows, last_positions]


def pool_and_normalize(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    """Pool with the last token and L2-normalize in float32.

    Args:
        last_hidden_states: Tensor of shape ``(batch, seq_len, hidden)``.
        attention_mask: Tensor of shape ``(batch, seq_len)``; 1 for real tokens.

    Returns:
        Float32 tensor of shape ``(batch, hidden)`` with unit L2 norm per row.
    """
    pooled = last_token_pool(last_hidden_states, attention_mask).float()
    return functional.normalize(pooled, p=2, dim=1)

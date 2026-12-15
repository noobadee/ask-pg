"""Tests for embedder.pooling."""

import pytest

torch = pytest.importorskip("torch")

from ingest.embedder.pooling import last_token_pool, pool_and_normalize  # noqa: E402


def test_last_token_pool_left_padding_takes_final_position() -> None:
    hidden = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)
    mask = torch.tensor([[0, 1, 1], [1, 1, 1]])

    pooled = last_token_pool(hidden, mask)

    assert torch.equal(pooled, hidden[:, -1])


def test_last_token_pool_right_padding_takes_last_real_token() -> None:
    hidden = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])

    pooled = last_token_pool(hidden, mask)

    assert torch.equal(pooled[0], hidden[0, 1])
    assert torch.equal(pooled[1], hidden[1, 2])


def test_pool_and_normalize_returns_unit_norm_float32_rows() -> None:
    hidden = torch.randn(4, 5, 8, dtype=torch.bfloat16)
    mask = torch.ones(4, 5, dtype=torch.long)

    vectors = pool_and_normalize(hidden, mask)

    assert vectors.dtype == torch.float32
    assert torch.allclose(vectors.norm(dim=1), torch.ones(4), atol=1e-5)

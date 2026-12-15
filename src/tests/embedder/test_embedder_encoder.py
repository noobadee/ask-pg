"""Tests for embedder.encoder using a mocked tokenizer and model."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

torch = pytest.importorskip("torch")

from transformers import AutoTokenizer  # noqa: E402

from ingest.embedder.encoder import QwenEncoder  # noqa: E402
from ingest.embedder.store import EmbeddingSettings  # noqa: E402


def make_encoder(rows: int = 2) -> tuple[QwenEncoder, MagicMock]:
    """Build an encoder around a mocked tokenizer and model."""
    tokenizer = MagicMock(
        return_value={
            "input_ids": torch.ones(rows, 3, dtype=torch.long),
            "attention_mask": torch.ones(rows, 3, dtype=torch.long),
        }
    )
    model = MagicMock(
        return_value=SimpleNamespace(last_hidden_state=torch.randn(rows, 3, 8))
    )
    return QwenEncoder(tokenizer, model, max_length=123), tokenizer


def test_encode_documents_returns_unit_norm_numpy_rows_and_passes_settings() -> None:
    encoder, tokenizer = make_encoder(rows=2)

    vectors = encoder.encode_documents(["first", "second"])

    assert vectors.shape == (2, 8)
    assert vectors.dtype.name == "float32"
    assert abs(float((vectors**2).sum(axis=1)[0]) - 1.0) < 1e-5
    args, kwargs = tokenizer.call_args
    assert args[0] == ["first", "second"]
    assert kwargs["max_length"] == 123
    assert kwargs["padding"] is True
    assert kwargs["truncation"] is True


def test_encode_queries_adds_instruction_prefix() -> None:
    encoder, tokenizer = make_encoder(rows=1)

    encoder.encode_queries(["work_mem"], task="T")

    assert tokenizer.call_args.args[0] == ["Instruct: T\nQuery:work_mem"]


def test_encode_queries_rejects_empty_query() -> None:
    encoder, _ = make_encoder(rows=1)

    with pytest.raises(ValueError, match="must not be empty"):
        encoder.encode_queries(["  "])


def test_load_raises_when_tokenizer_cannot_be_loaded() -> None:
    with patch.object(AutoTokenizer, "from_pretrained", return_value=None):
        with pytest.raises(RuntimeError, match="Could not load a tokenizer"):
            QwenEncoder.load(EmbeddingSettings(), threads=torch.get_num_threads())

"""Tests for embedder.encoder using a mocked tokenizer and model."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from transformers import AutoTokenizer

from ingest.embedder.store import EmbeddingSettings

torch = pytest.importorskip("torch")

from ingest.embedder.encoder import QwenEncoder  # noqa: E402


def test_load_raises_when_tokenizer_cannot_be_loaded() -> None:
    with patch.object(AutoTokenizer, "from_pretrained", return_value=None):
        with pytest.raises(RuntimeError, match="Could not load a tokenizer"):
            QwenEncoder.load(EmbeddingSettings(), threads=torch.get_num_threads())


def test_encode_documents_returns_unit_norm_numpy_rows_and_passes_settings() -> None:
    attention_mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    tokenizer = MagicMock(
        return_value={
            "input_ids": torch.ones(2, 3, dtype=torch.long),
            "attention_mask": attention_mask,
        }
    )
    model = MagicMock(
        return_value=SimpleNamespace(last_hidden_state=torch.randn(2, 3, 8))
    )
    encoder = QwenEncoder(tokenizer, model, max_length=123)

    vectors = encoder.encode_documents(["first", "second"])

    assert vectors.shape == (2, 8)
    assert vectors.dtype.name == "float32"
    assert abs(float((vectors**2).sum(axis=1)[0]) - 1.0) < 1e-5
    _, kwargs = tokenizer.call_args
    assert kwargs["max_length"] == 123
    assert kwargs["padding"] is True
    assert kwargs["truncation"] is True

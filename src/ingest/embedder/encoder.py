"""Document encoder for Qwen3-Embedding running locally with transformers."""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from ingest.embedder.pooling import pool_and_normalize
from ingest.embedder.store import EmbeddingSettings

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


class QwenEncoder:
    """Qwen3-Embedding document encoder: left padding, last-token pooling, L2 norm."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        model: torch.nn.Module,
        max_length: int,
    ) -> None:
        """Wrap a loaded tokenizer and model.

        Args:
            tokenizer: Tokenizer with left padding.
            model: Qwen3 embedding model in eval mode.
            max_length: Truncation length in tokens.
        """
        self._tokenizer = tokenizer
        self._model = model
        self._max_length = max_length

    @classmethod
    def load(cls, settings: EmbeddingSettings, threads: int) -> QwenEncoder:
        """Load the model and tokenizer described by ``settings``.

        Args:
            settings: Model id, dtype and max length.
            threads: Torch intra-op thread count.

        Returns:
            A ready encoder.

        Raises:
            RuntimeError: If no tokenizer could be loaded for ``settings.model_id``.
        """
        torch.set_num_threads(threads)
        tokenizer = AutoTokenizer.from_pretrained(
            settings.model_id, padding_side="left"
        )
        if tokenizer is None:
            raise RuntimeError(f"Could not load a tokenizer for {settings.model_id}")
        model = AutoModel.from_pretrained(
            settings.model_id, dtype=DTYPES[settings.dtype]
        ).eval()
        return cls(tokenizer, model, settings.max_length)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Embed documents.

        Args:
            texts: Texts to embed, without any instruction prefix.

        Returns:
            Float32 array of shape ``(len(texts), hidden_size)`` with unit-norm rows.
        """
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        with torch.inference_mode():
            hidden = self._model(**encoded).last_hidden_state
            vectors = pool_and_normalize(hidden, encoded["attention_mask"])
        return vectors.numpy()

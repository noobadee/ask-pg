"""Document and query encoder for Qwen3-Embedding running locally with transformers."""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from ingest.embedder.pooling import pool_and_normalize
from ingest.embedder.queries import DEFAULT_TASK, format_query
from ingest.embedder.store import EmbeddingSettings

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


class QwenEncoder:
    """Qwen3-Embedding encoder: left padding, last-token pooling, L2 normalization."""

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
        """Embed documents. No instruction prefix is added.

        Args:
            texts: Texts to embed.

        Returns:
            Float32 array of shape ``(len(texts), hidden_size)`` with unit-norm rows.
        """
        return self._embed(texts)

    def encode_queries(
        self, queries: list[str], task: str = DEFAULT_TASK
    ) -> np.ndarray:
        """Embed queries with the model's instruction prefix.

        Args:
            queries: Raw user queries.
            task: One-sentence task description placed in the instruction.

        Returns:
            Float32 array of shape ``(len(queries), hidden_size)`` with unit-norm rows.

        Raises:
            ValueError: If any query is empty.
        """
        return self._embed([format_query(query, task) for query in queries])

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Tokenize, run the model, pool and normalize."""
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

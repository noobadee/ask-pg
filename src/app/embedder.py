"""Query embedding with a model that stays loaded."""

import threading
from collections.abc import Callable
from typing import Protocol

from ingest.embedder.queries import DEFAULT_TASK
from ingest.embedder.store import EmbeddingSettings


class QueryEmbedder(Protocol):
    """Anything that turns a question into a pgvector literal."""

    def embed(self, query: str) -> str:
        """Embed one question.

        Args:
            query: Question string.

        Returns:
            The vector as a pgvector text literal.
        """
        ...


class LocalEmbedder:
    """Embed queries on the local CPU, one at a time."""

    def __init__(self, encode: Callable[[str], list[float]]) -> None:
        """Store the encoding function.

        Args:
            encode: Function returning the vector of one question.
        """

        self._encode = encode
        self._lock = threading.Lock()

    def embed(self, query: str) -> str:
        """Embed one question.

        Args:
            query: Question string.

        Returns:
            The vector as a pgvector text literal.
        """

        with self._lock:
            vector = self._encode(query)

        return f"[{','.join(map(repr, vector))}]"


def load_local_embedder(threads: int = 8) -> LocalEmbedder:
    """Load the Qwen model and warm it up.

    Args:
        threads: CPU threads for the model.

    Returns:
        The ready embedder.

    Raises:
        OSError: If the model weights cannot be read.
    """

    # Imported here so that importing this module does not load torch.
    from ingest.embedder.encoder import QwenEncoder

    settings = EmbeddingSettings(
        model_id="Qwen/Qwen3-Embedding-0.6B",
        dimension=1024,
        dtype="float32",
        max_length=4096,
        role="document",
    )
    encoder = QwenEncoder.load(settings, threads)

    def encode(query: str) -> list[float]:
        return encoder.encode_queries([query], DEFAULT_TASK)[0].tolist()

    encode("warm-up")

    return LocalEmbedder(encode)

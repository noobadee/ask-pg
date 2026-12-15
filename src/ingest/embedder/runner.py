"""Embed pending chunks batch by batch, committing each batch to the store."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ingest.embedder.batching import EmbedItem, build_batches
from ingest.embedder.store import EmbeddingStore

ProgressCallback = Callable[[int, int, float], None]


class Encoder(Protocol):
    """Anything that turns document texts into unit-norm float32 vectors."""

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Embed documents.

        Args:
            texts: Texts to embed, without any instruction prefix.

        Returns:
            Array of shape ``(len(texts), dimension)``.
        """
        ...


@dataclass(frozen=True)
class RunStats:
    """Summary of one embedding run.

    Attributes:
        embedded: Number of chunks embedded in this run.
        tokens: Chunker token count of the embedded chunks.
        seconds: Wall-clock duration.
    """

    embedded: int
    tokens: int
    seconds: float

    @property
    def tokens_per_second(self) -> float:
        """Throughput of the run, 0.0 if nothing was embedded."""
        return self.tokens / self.seconds if self.seconds > 0 else 0.0


def select_pending(items: list[EmbedItem], cached_hashes: set[str]) -> list[EmbedItem]:
    """Drop items that are cached, and duplicates of the same content hash.

    Args:
        items: Candidate items.
        cached_hashes: Content hashes that already have a vector.

    Returns:
        Items still to embed, in input order, one per content hash.
    """
    seen = set(cached_hashes)
    pending = []
    for item in items:
        if item.content_hash in seen:
            continue
        seen.add(item.content_hash)
        pending.append(item)
    return pending


def embed_pending(
    pending: list[EmbedItem],
    encoder: Encoder,
    store: EmbeddingStore,
    max_batch_tokens: int,
    on_progress: ProgressCallback | None = None,
) -> RunStats:
    """Embed items longest batch first and commit after every batch.

    Longest-first surfaces out-of-memory problems immediately instead of hours in.
    Completed batches stay in the store if the run is interrupted.

    Args:
        pending: Items to embed (already filtered by ``select_pending``).
        encoder: Encoder producing one vector per text.
        store: Destination store.
        max_batch_tokens: Padded-token budget per batch.
        on_progress: Optional callback with (tokens done, total tokens, elapsed seconds).

    Returns:
        Statistics of the run.
    """
    batches = build_batches(pending, max_batch_tokens)
    total_tokens = sum(item.token_count for item in pending)
    done_tokens = 0
    start = time.perf_counter()
    for batch in reversed(batches):
        vectors = encoder.encode_documents([item.text for item in batch])
        store.put_many(
            {
                item.content_hash: vector
                for item, vector in zip(batch, vectors, strict=True)
            }
        )
        done_tokens += sum(item.token_count for item in batch)
        if on_progress is not None:
            on_progress(done_tokens, total_tokens, time.perf_counter() - start)
    return RunStats(len(pending), done_tokens, time.perf_counter() - start)

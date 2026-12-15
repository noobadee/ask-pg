"""Pure helpers for loading chunks, sampling them and building length-sorted batches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EmbedItem:
    """A chunk reduced to the fields needed for embedding.

    Attributes:
        chunk_id: Stable chunk identifier, ``<unit_id>:<NNN>``.
        text: The exact string to embed (the chunk's ``embed_text``).
        token_count: Qwen token count of ``text`` as recorded by the chunker.
    """

    chunk_id: str
    text: str
    token_count: int


def load_items(path: Path) -> list[EmbedItem]:
    """Load embedding inputs from a ``chunks.jsonl`` file.

    Args:
        path: Path to the JSON Lines file written by the chunker.

    Returns:
        One ``EmbedItem`` per non-empty line, in file order.

    Raises:
        ValueError: If a line is not valid JSON or lacks a required field.
        FileNotFoundError: If ``path`` does not exist.
    """
    items: list[EmbedItem] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                items.append(
                    EmbedItem(
                        chunk_id=record["chunk_id"],
                        text=record["embed_text"],
                        token_count=record["token_count"],
                    )
                )
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            except KeyError as exc:
                raise ValueError(f"{path}:{line_number}: missing field {exc}") from exc
    return items


def sample_evenly(items: list[EmbedItem], size: int) -> list[EmbedItem]:
    """Pick a deterministic sample that spans the token-length distribution.

    Items are sorted by token count and picked at evenly spaced ranks, so the sample
    keeps the same length quantiles as the full corpus.

    Args:
        items: Candidate items.
        size: Number of items wanted. If it is at least ``len(items)``, all items
            are returned.

    Returns:
        Sampled items sorted by ascending token count.

    Raises:
        ValueError: If ``size`` is less than 1.
    """
    if size < 1:
        raise ValueError(f"size must be at least 1, got {size}")
    ordered = sorted(items, key=lambda item: (item.token_count, item.chunk_id))
    if size >= len(ordered):
        return ordered
    if size == 1:
        return [ordered[len(ordered) // 2]]
    step = (len(ordered) - 1) / (size - 1)
    return [ordered[int(rank * step + 0.5)] for rank in range(size)]


def build_batches(
    items: list[EmbedItem], max_batch_tokens: int
) -> list[list[EmbedItem]]:
    """Group items into length-sorted batches bounded by padded token count.

    A batch is padded to its longest item, so ``len(batch) * longest`` must stay within
    ``max_batch_tokens``. An item longer than the budget gets a batch of its own.

    Args:
        items: Items to batch.
        max_batch_tokens: Upper bound on ``batch_size * longest_token_count``.

    Returns:
        Batches in ascending length order.

    Raises:
        ValueError: If ``max_batch_tokens`` is less than 1.
    """
    if max_batch_tokens < 1:
        raise ValueError(f"max_batch_tokens must be at least 1, got {max_batch_tokens}")
    ordered = sorted(items, key=lambda item: (item.token_count, item.chunk_id))
    batches: list[list[EmbedItem]] = []
    current: list[EmbedItem] = []
    for item in ordered:
        if current and (len(current) + 1) * item.token_count > max_batch_tokens:
            batches.append(current)
            current = []
        current.append(item)
    if current:
        batches.append(current)
    return batches

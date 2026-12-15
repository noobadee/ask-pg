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
        content_hash: SHA-256 of ``text`` as recorded by the chunker; the cache key.
    """

    chunk_id: str
    text: str
    token_count: int
    content_hash: str


def _is_selected(
    record: dict[str, object],
    doc_types: frozenset[str] | None,
    exclude_doc_types: frozenset[str] | None,
    unit_ids: frozenset[str] | None,
) -> bool:
    """Decide whether a chunk record passes the load-time filters."""
    if doc_types is not None and record["doc_type"] not in doc_types:
        return False
    if exclude_doc_types is not None and record["doc_type"] in exclude_doc_types:
        return False
    return unit_ids is None or record["unit_id"] in unit_ids


def load_items(
    path: Path,
    doc_types: frozenset[str] | None = None,
    exclude_doc_types: frozenset[str] | None = None,
    unit_ids: frozenset[str] | None = None,
) -> list[EmbedItem]:
    """Load embedding inputs from a ``chunks.jsonl`` file.

    Args:
        path: Path to the JSON Lines file written by the chunker.
        doc_types: If given, keep only chunks whose ``doc_type`` is in this set.
        exclude_doc_types: If given, drop chunks whose ``doc_type`` is in this set.
        unit_ids: If given, keep only chunks whose ``unit_id`` is in this set.

    Returns:
        One ``EmbedItem`` per selected line, in file order.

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
                if not _is_selected(record, doc_types, exclude_doc_types, unit_ids):
                    continue
                items.append(
                    EmbedItem(
                        chunk_id=record["chunk_id"],
                        text=record["embed_text"],
                        token_count=record["token_count"],
                        content_hash=record["content_hash"],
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

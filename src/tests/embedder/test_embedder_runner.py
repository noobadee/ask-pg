"""Tests for embedder.runner."""

from pathlib import Path

import numpy as np
import pytest

from ingest.embedder.batching import EmbedItem
from ingest.embedder.runner import RunStats, embed_pending, select_pending
from ingest.embedder.store import EmbeddingSettings, EmbeddingStore

SETTINGS = EmbeddingSettings(dimension=2)


class FakeEncoder:
    """Encoder stub that records calls and can fail on a chosen call."""

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls: list[list[str]] = []
        self._fail_on_call = fail_on_call

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        self.calls.append(texts)
        if self._fail_on_call == len(self.calls):
            raise RuntimeError("boom")
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(texts), 1))


def make_item(name: str, tokens: int, content_hash: str | None = None) -> EmbedItem:
    return EmbedItem(
        f"u:{name}", f"text-{name}", tokens, content_hash or f"hash-{name}"
    )


def test_select_pending_skips_cached_and_duplicate_hashes() -> None:
    items = [make_item("a", 1), make_item("b", 1), make_item("c", 1, "hash-a")]

    pending = select_pending(items, cached_hashes={"hash-b"})

    assert [item.chunk_id for item in pending] == ["u:a"]


def test_embed_pending_stores_every_vector_and_reports_stats(tmp_path: Path) -> None:
    items = [make_item("a", 100), make_item("b", 200), make_item("c", 300)]
    encoder = FakeEncoder()

    with EmbeddingStore.open(tmp_path / "e.sqlite", SETTINGS) as store:
        stats = embed_pending(items, encoder, store, max_batch_tokens=400)

        assert store.cached_hashes() == {"hash-a", "hash-b", "hash-c"}
    assert stats.embedded == 3
    assert stats.tokens == 600


def test_embed_pending_processes_longest_batch_first(tmp_path: Path) -> None:
    items = [make_item("short", 10), make_item("long", 1000)]
    encoder = FakeEncoder()

    with EmbeddingStore.open(tmp_path / "e.sqlite", SETTINGS) as store:
        embed_pending(items, encoder, store, max_batch_tokens=500)

    assert encoder.calls[0] == ["text-long"]


def test_embed_pending_reports_progress_up_to_total(tmp_path: Path) -> None:
    items = [make_item("a", 100), make_item("b", 300)]
    events: list[tuple[int, int]] = []

    def record(done: int, total: int, elapsed: float) -> None:
        events.append((done, total))

    with EmbeddingStore.open(tmp_path / "e.sqlite", SETTINGS) as store:
        embed_pending(
            items, FakeEncoder(), store, max_batch_tokens=350, on_progress=record
        )

    assert events[-1] == (400, 400)
    assert [done for done, _ in events] == sorted(done for done, _ in events)


def test_interrupted_run_keeps_finished_batches_and_resumes(tmp_path: Path) -> None:
    items = [make_item("a", 100), make_item("b", 1000)]
    path = tmp_path / "e.sqlite"

    with EmbeddingStore.open(path, SETTINGS) as store:
        with pytest.raises(RuntimeError, match="boom"):
            embed_pending(
                items, FakeEncoder(fail_on_call=2), store, max_batch_tokens=500
            )
        assert store.cached_hashes() == {"hash-b"}

    with EmbeddingStore.open(path, SETTINGS) as store:
        pending = select_pending(items, store.cached_hashes())
        resumed = FakeEncoder()
        embed_pending(pending, resumed, store, max_batch_tokens=500)

        assert [item.chunk_id for item in pending] == ["u:a"]
        assert resumed.calls == [["text-a"]]
        assert store.count() == 2


def test_run_stats_throughput_handles_zero_duration() -> None:
    assert RunStats(embedded=0, tokens=0, seconds=0.0).tokens_per_second == 0.0
    assert RunStats(embedded=1, tokens=100, seconds=4.0).tokens_per_second == 25.0

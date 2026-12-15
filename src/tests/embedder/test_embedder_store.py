"""Tests for embedder.store."""

from pathlib import Path

import numpy as np
import pytest

from ingest.embedder.store import EmbeddingSettings, EmbeddingStore

SETTINGS = EmbeddingSettings(dimension=3)


def test_roundtrip_preserves_float32_vectors(tmp_path: Path) -> None:
    vector = np.array([0.5, -1.25, 3.0], dtype=np.float32)

    with EmbeddingStore.open(tmp_path / "e.sqlite", SETTINGS) as store:
        store.put_many({"h1": vector})
        fetched = store.get_many(["h1", "missing"])

    assert set(fetched) == {"h1"}
    assert fetched["h1"].dtype == np.float32
    assert np.array_equal(fetched["h1"], vector)


def test_data_survives_reopen_and_reports_cached_hashes(tmp_path: Path) -> None:
    path = tmp_path / "e.sqlite"
    with EmbeddingStore.open(path, SETTINGS) as store:
        store.put_many({"h1": np.zeros(3), "h2": np.ones(3)})

    with EmbeddingStore.open(path, SETTINGS) as store:
        assert store.cached_hashes() == {"h1", "h2"}
        assert store.count() == 2


def test_put_many_replaces_existing_row(tmp_path: Path) -> None:
    with EmbeddingStore.open(tmp_path / "e.sqlite", SETTINGS) as store:
        store.put_many({"h1": np.zeros(3)})
        store.put_many({"h1": np.ones(3)})

        assert store.count() == 1
        assert np.array_equal(
            store.get_many(["h1"])["h1"], np.ones(3, dtype=np.float32)
        )


def test_put_many_rejects_wrong_shape_and_writes_nothing(tmp_path: Path) -> None:
    with EmbeddingStore.open(tmp_path / "e.sqlite", SETTINGS) as store:
        with pytest.raises(ValueError, match="expected"):
            store.put_many({"good": np.zeros(3), "bad": np.zeros(4)})

        assert store.count() == 0


def test_open_rejects_different_settings(tmp_path: Path) -> None:
    path = tmp_path / "e.sqlite"
    EmbeddingStore.open(path, SETTINGS).close()

    with pytest.raises(ValueError, match="different settings"):
        EmbeddingStore.open(path, EmbeddingSettings(dimension=3, dtype="bfloat16"))


def test_get_many_handles_more_hashes_than_one_query_chunk(tmp_path: Path) -> None:
    small = EmbeddingSettings(dimension=1)
    hashes = [f"h{i}" for i in range(1200)]

    with EmbeddingStore.open(tmp_path / "e.sqlite", small) as store:
        store.put_many({h: np.array([float(i)]) for i, h in enumerate(hashes)})
        fetched = store.get_many(hashes)

    assert len(fetched) == 1200
    assert fetched["h1199"][0] == 1199.0

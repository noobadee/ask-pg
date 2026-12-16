"""Tests for the pgvector loader. The database connection is mocked."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ingest.vector_store import __main__ as cli
from ingest.vector_store.loader import (
    DIMENSION,
    EXPECTED_SETTINGS,
    FIELDS,
    join_rows,
    read_chunks,
    read_vectors,
    sync_rows,
)


def make_chunk(content_hash: str, doc_type: str = "admin") -> dict[str, object]:
    chunk: dict[str, object] = dict.fromkeys(FIELDS, "x")
    chunk.update(
        content_hash=content_hash, chunk_id=f"{content_hash}:000", doc_type=doc_type
    )
    return chunk


def make_store(path: Path, settings: dict[str, object], size: int = DIMENSION) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE meta (key TEXT, value TEXT)")
        db.execute("CREATE TABLE embeddings (content_hash TEXT, vector BLOB)")
        db.execute("INSERT INTO meta VALUES ('settings', ?)", (json.dumps(settings),))
        vector = np.full(size, 0.5, dtype=np.float32).tobytes()
        db.execute("INSERT INTO embeddings VALUES ('a', ?)", (vector,))


def test_read_chunks_keeps_only_table_fields(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    path.write_text(
        json.dumps({**make_chunk("a"), "extra": 1}) + "\n\n", encoding="utf-8"
    )

    chunks = read_chunks(path)

    assert chunks == [make_chunk("a")]


def test_read_vectors_returns_pgvector_literal(tmp_path: Path) -> None:
    make_store(tmp_path / "e.sqlite", dict(EXPECTED_SETTINGS))

    literal = read_vectors(tmp_path / "e.sqlite")["a"]

    assert json.loads(literal) == [0.5] * DIMENSION


@pytest.mark.parametrize(
    ("settings", "size"),
    [({**EXPECTED_SETTINGS, "role": "query"}, DIMENSION), (dict(EXPECTED_SETTINGS), 8)],
)
def test_read_vectors_rejects_wrong_input(
    tmp_path: Path, settings: dict[str, object], size: int
) -> None:
    make_store(tmp_path / "e.sqlite", settings, size)

    with pytest.raises(ValueError):
        read_vectors(tmp_path / "e.sqlite")


def test_join_rows_skips_allowed_doc_types() -> None:
    chunks = [make_chunk("a"), make_chunk("b", "release_notes")]

    rows = join_rows(chunks, {"a": "[1]"}, {"release_notes"})

    assert [(row["content_hash"], row["embedding"]) for row in rows] == [("a", "[1]")]


def test_join_rows_rejects_other_missing_vectors() -> None:
    with pytest.raises(ValueError, match="1 chunks have no embedding"):
        join_rows([make_chunk("a")], {}, {"release_notes"})


def test_sync_rows_deletes_then_upserts() -> None:
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.rowcount = 2

    result = sync_rows(connection, [make_chunk("a")])

    assert result == (2, 2)
    assert [call[0] for call in cursor.method_calls] == ["execute", "executemany"]


def test_sync_rows_refuses_to_empty_the_table() -> None:
    connection = MagicMock()

    with pytest.raises(ValueError):
        sync_rows(connection, [])

    connection.cursor.assert_not_called()


def test_load_reports_counts() -> None:
    chunks = [make_chunk("a"), make_chunk("b", "release_notes")]

    with (
        patch.object(cli, "read_chunks", return_value=chunks),
        patch.object(cli, "read_vectors", return_value={"a": "[1]"}),
        patch.object(cli, "sync_rows", return_value=(1, 0)),
        patch.object(cli, "connection_settings", return_value={}),
        patch.object(cli.psycopg, "connect"),
    ):
        stats = cli.load(Path("chunks"), Path("db"))

    assert (stats.rows, stats.written, stats.deleted, stats.skipped) == (1, 1, 0, 1)


def test_connection_settings_reads_postgres_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("HOST", "PORT", "DB", "USER", "PASSWORD"):
        monkeypatch.setenv(f"POSTGRES_{name}", name.lower())
    monkeypatch.delenv("POSTGRES_SSLMODE", raising=False)

    settings = cli.connection_settings()

    assert settings == {
        "host": "host",
        "port": "port",
        "dbname": "db",
        "user": "user",
        "password": "password",
    }


def test_connection_settings_names_missing_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("POSTGRES_HOST", raising=False)

    with pytest.raises(ValueError, match="POSTGRES_HOST"):
        cli.connection_settings()

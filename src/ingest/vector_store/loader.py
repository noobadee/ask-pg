"""Load chunk metadata and embeddings into the pgvector ``chunks`` table."""

import json
import sqlite3
from collections.abc import Collection, Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg

DIMENSION = 1024
EXPECTED_SETTINGS: Mapping[str, str | int] = {
    "dimension": DIMENSION,
    "dtype": "float32",
    "model_id": "Qwen/Qwen3-Embedding-0.6B",
    "role": "document",
}
FIELDS = (
    "content_hash",
    "chunk_id",
    "unit_id",
    "parent_id",
    "anchor_id",
    "url",
    "doc_type",
    "breadcrumb",
    "command_names",
    "guc_name",
    "text",
    "embed_text",
    "token_count",
    "oversized",
)

DELETE_STALE = "DELETE FROM chunks WHERE content_hash <> ALL(%s)"

# The WHERE clause leaves identical rows untouched, so a rerun writes nothing.
UPSERT = """
INSERT INTO chunks AS c (
    content_hash, chunk_id, unit_id, parent_id, anchor_id, url, doc_type, breadcrumb,
    command_names, guc_name, text, embed_text, token_count, oversized, embedding
) VALUES (
    %(content_hash)s, %(chunk_id)s, %(unit_id)s, %(parent_id)s, %(anchor_id)s, %(url)s,
    %(doc_type)s, %(breadcrumb)s, %(command_names)s, %(guc_name)s, %(text)s,
    %(embed_text)s, %(token_count)s, %(oversized)s, %(embedding)s::vector
)
ON CONFLICT (content_hash) DO UPDATE SET
    (chunk_id, unit_id, parent_id, anchor_id, url, doc_type, breadcrumb,
     command_names, guc_name, text, embed_text, token_count, oversized, embedding)
  = (excluded.chunk_id, excluded.unit_id, excluded.parent_id, excluded.anchor_id,
     excluded.url, excluded.doc_type, excluded.breadcrumb, excluded.command_names,
     excluded.guc_name, excluded.text, excluded.embed_text, excluded.token_count,
     excluded.oversized, excluded.embedding)
WHERE
    (c.chunk_id, c.unit_id, c.parent_id, c.anchor_id, c.url, c.doc_type, c.breadcrumb,
     c.command_names, c.guc_name, c.text, c.embed_text, c.token_count, c.oversized, c.embedding)
  IS DISTINCT FROM
    (excluded.chunk_id, excluded.unit_id, excluded.parent_id, excluded.anchor_id,
     excluded.url, excluded.doc_type, excluded.breadcrumb, excluded.command_names,
     excluded.guc_name, excluded.text, excluded.embed_text, excluded.token_count,
     excluded.oversized, excluded.embedding)
"""


@dataclass(frozen=True)
class LoadStats:
    """Outcome of one load.

    Attributes:
        rows: Chunks that have a vector and belong in the table.
        written: Rows inserted or changed.
        deleted: Stale rows removed.
        skipped: Chunks left out because they were deliberately not embedded.
    """

    rows: int
    written: int
    deleted: int
    skipped: int


def read_chunks(path: Path) -> list[dict[str, object]]:
    """Read chunk records from a JSON Lines file.

    Args:
        path: The ``chunks.jsonl`` file.

    Returns:
        One dictionary per non-blank line, limited to the table's columns.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If a record lacks a required field.
    """
    with path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    return [{field: record[field] for field in FIELDS} for record in records]


def read_vectors(path: Path) -> dict[str, str]:
    """Read embeddings as pgvector text literals.

    Args:
        path: The ``embeddings.sqlite`` database.

    Returns:
        Mapping of content hash to a literal such as ``[0.1,0.2]``.

    Raises:
        sqlite3.OperationalError: If the database cannot be opened.
        ValueError: If the stored settings or a vector's size are wrong.
    """
    uri = f"{path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        row = db.execute("SELECT value FROM meta WHERE key = 'settings'").fetchone()
        settings = json.loads(row[0]) if row else {}
        for key, expected in EXPECTED_SETTINGS.items():
            if settings.get(key) != expected:
                raise ValueError(f"embedding setting {key!r} is not {expected!r}")
        vectors = {}
        for content_hash, blob in db.execute(
            "SELECT content_hash, vector FROM embeddings"
        ):
            if len(blob) != DIMENSION * 4:
                raise ValueError(f"wrong vector size for {content_hash}")
            values = np.frombuffer(blob, dtype=np.float32).tolist()
            vectors[content_hash] = f"[{','.join(map(repr, values))}]"
    return vectors


def join_rows(
    chunks: list[dict[str, object]],
    vectors: Mapping[str, str],
    unembedded_doc_types: Collection[str],
) -> list[dict[str, object]]:
    """Attach vectors to chunks by content hash.

    Args:
        chunks: Records from ``read_chunks``.
        vectors: Literals from ``read_vectors``.
        unembedded_doc_types: Document types allowed to have no vector.

    Returns:
        Chunk records that have a vector, each with an ``embedding`` key.

    Raises:
        ValueError: If any other chunk has no vector.
    """
    rows = []
    missing = []
    for chunk in chunks:
        vector = vectors.get(str(chunk["content_hash"]))
        if vector is not None:
            rows.append({**chunk, "embedding": vector})
        elif chunk["doc_type"] not in unembedded_doc_types:
            missing.append(chunk["chunk_id"])
    if missing:
        raise ValueError(
            f"{len(missing)} chunks have no embedding (first: {missing[0]}); run the embedder"
        )
    return rows


def sync_rows(
    connection: psycopg.Connection, rows: list[dict[str, object]]
) -> tuple[int, int]:
    """Make the table match ``rows`` in a single transaction.

    Args:
        connection: Open database connection.
        rows: The complete desired contents of the table.

    Returns:
        Number of rows written and number of rows deleted.

    Raises:
        ValueError: If ``rows`` is empty, which would wipe the table.
        psycopg.Error: If a statement fails; nothing is changed.
    """
    if not rows:
        raise ValueError("no rows to load; refusing to empty the table")
    with connection.transaction(), connection.cursor() as cursor:
        cursor.execute(DELETE_STALE, ([row["content_hash"] for row in rows],))
        deleted = cursor.rowcount
        cursor.executemany(UPSERT, rows)
        written = cursor.rowcount
    return written, deleted

"""Command line entry point: ``python -m vectorstore``.

Connection settings come from the standard libpq variables (PGHOST, PGPORT,
PGDATABASE, PGUSER, PGPASSWORD, PGSSLMODE).
"""

import argparse
from pathlib import Path

import psycopg

from ingest.vector_store.loader import (
    LoadStats,
    join_rows,
    read_chunks,
    read_vectors,
    sync_rows,
)

UNEMBEDDED_DOC_TYPES = frozenset({"release_notes"})


def load(chunks_path: Path, db_path: Path) -> LoadStats:
    """Load chunks and vectors into PostgreSQL.

    Args:
        chunks_path: The ``chunks.jsonl`` file.
        db_path: The ``embeddings.sqlite`` database.

    Returns:
        Counts describing the load.

    Raises:
        ValueError: If the inputs do not match each other.
        psycopg.Error: If the database cannot be reached or rejects the load.
    """
    chunks = read_chunks(chunks_path)
    rows = join_rows(chunks, read_vectors(db_path), UNEMBEDDED_DOC_TYPES)
    with psycopg.connect() as connection:
        written, deleted = sync_rows(connection, rows)
    return LoadStats(len(rows), written, deleted, len(chunks) - len(rows))


def main() -> None:
    """Parse arguments, run the load and print the counts."""
    parser = argparse.ArgumentParser(prog="python -m vectorstore")
    parser.add_argument("--chunks", type=Path, default=Path("src/out/chunks.jsonl"))
    parser.add_argument("--db", type=Path, default=Path("src/out/embeddings.sqlite"))
    args = parser.parse_args()
    stats = load(args.chunks, args.db)
    print(
        f"rows={stats.rows} written={stats.written} deleted={stats.deleted} skipped={stats.skipped}"
    )


if __name__ == "__main__":
    main()

"""SQLite-backed embedding cache keyed by chunk content hash."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS embeddings (
    content_hash TEXT PRIMARY KEY,
    vector BLOB NOT NULL
) WITHOUT ROWID;
"""
SETTINGS_KEY = "settings"
LOOKUP_CHUNK_SIZE = 500


@dataclass(frozen=True)
class EmbeddingSettings:
    """Everything that changes the vectors a chunk produces.

    A store is bound to one settings value; opening it with different settings fails, so
    vectors from different configurations are never mixed.

    Attributes:
        model_id: Hugging Face model id.
        dimension: Length of each stored vector.
        max_length: Tokenizer truncation length.
        dtype: Model dtype name.
        role: Whether the texts are ``document`` or ``query`` inputs.
    """

    model_id: str = "Qwen/Qwen3-Embedding-0.6B"
    dimension: int = 1024
    max_length: int = 4096
    dtype: str = "float32"
    role: str = "document"

    def to_json(self) -> str:
        """Serialize to a canonical JSON string.

        Returns:
            JSON with sorted keys.
        """
        return json.dumps(asdict(self), sort_keys=True)


class EmbeddingStore:
    """Persistent mapping of content hash to float32 embedding.

    Each ``put_many`` call is one committed transaction, so an interrupted run keeps
    every completed batch and can resume.
    """

    def __init__(
        self, connection: sqlite3.Connection, settings: EmbeddingSettings
    ) -> None:
        """Wrap an open connection.

        Args:
            connection: Open SQLite connection whose schema already exists.
            settings: Settings the store is bound to.
        """
        self._connection = connection
        self._settings = settings

    @classmethod
    def open(cls, path: Path, settings: EmbeddingSettings) -> EmbeddingStore:
        """Open or create a store and bind it to ``settings``.

        Args:
            path: SQLite file path. Parent directories are created.
            settings: Settings that must match any existing store.

        Returns:
            An open store. Use it as a context manager so it is closed.

        Raises:
            ValueError: If the file was created with different settings.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(SCHEMA)
            with connection:
                row = connection.execute(
                    "SELECT value FROM meta WHERE key = ?", (SETTINGS_KEY,)
                ).fetchone()
                if row is None:
                    connection.execute(
                        "INSERT INTO meta (key, value) VALUES (?, ?)",
                        (SETTINGS_KEY, settings.to_json()),
                    )
                elif row[0] != settings.to_json():
                    raise ValueError(
                        f"{path} was built with different settings.\n"
                        f"  stored:    {row[0]}\n  requested: {settings.to_json()}"
                    )
        except Exception:
            connection.close()
            raise
        return cls(connection, settings)

    def cached_hashes(self) -> set[str]:
        """Return the content hashes that already have a vector.

        Returns:
            Set of content hashes.
        """
        rows = self._connection.execute("SELECT content_hash FROM embeddings")
        return {row[0] for row in rows}

    def count(self) -> int:
        """Return the number of stored vectors.

        Returns:
            Row count.
        """
        return int(
            self._connection.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        )

    def put_many(self, vectors: Mapping[str, np.ndarray]) -> None:
        """Store vectors in a single transaction, replacing existing rows.

        Args:
            vectors: Mapping of content hash to a vector of shape ``(dimension,)``.

        Raises:
            ValueError: If any vector has the wrong shape. Nothing is written then.
        """
        rows = []
        for content_hash, vector in vectors.items():
            array = np.asarray(vector, dtype=np.float32)
            if array.shape != (self._settings.dimension,):
                raise ValueError(
                    f"vector for {content_hash} has shape {array.shape}, "
                    f"expected ({self._settings.dimension},)"
                )
            rows.append((content_hash, array.tobytes()))
        with self._connection:
            self._connection.executemany(
                "INSERT OR REPLACE INTO embeddings (content_hash, vector) VALUES (?, ?)",
                rows,
            )

    def get_many(self, content_hashes: list[str]) -> dict[str, np.ndarray]:
        """Fetch vectors for the given hashes. Missing hashes are omitted.

        Args:
            content_hashes: Hashes to look up.

        Returns:
            Mapping of content hash to float32 vector.
        """
        found: dict[str, np.ndarray] = {}
        for start in range(0, len(content_hashes), LOOKUP_CHUNK_SIZE):
            chunk = content_hashes[start : start + LOOKUP_CHUNK_SIZE]
            placeholders = ",".join("?" * len(chunk))
            query = (
                "SELECT content_hash, vector FROM embeddings "
                f"WHERE content_hash IN ({placeholders})"
            )
            rows = self._connection.execute(query, chunk)
            for content_hash, blob in rows:
                found[content_hash] = np.frombuffer(blob, dtype=np.float32)
        return found

    def close(self) -> None:
        """Close the underlying connection."""
        self._connection.close()

    def __enter__(self) -> EmbeddingStore:
        """Enter the context manager.

        Returns:
            This store.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the store on exit."""
        self.close()

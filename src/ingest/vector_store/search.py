"""Exact cosine search over the ``chunks`` table: ``python -m vectorstore.search``."""

import argparse
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass

import psycopg
from psycopg.conninfo import make_conninfo

from ingest.vector_store.__main__ import connection_settings

SEARCH = """
SELECT chunk_id, doc_type, 1 - (embedding <=> %(vector)s::vector) AS score
FROM chunks
WHERE doc_type <> ALL(%(excluded)s::text[])
ORDER BY embedding <=> %(vector)s::vector
LIMIT %(top_k)s
"""
TIMING_RUNS = 20


@dataclass(frozen=True)
class Hit:
    """One search result.

    Attributes:
        chunk_id: Chunk identifier.
        doc_type: Document type of the chunk.
        score: Cosine similarity to the query.
    """

    chunk_id: str
    doc_type: str
    score: float


def search(
    connection: psycopg.Connection, vector: str, top_k: int, excluded: Sequence[str]
) -> list[Hit]:
    """Return the chunks closest to a query vector.

    Args:
        connection: Open database connection.
        vector: Query embedding as a pgvector text literal.
        top_k: Number of results.
        excluded: Document types to leave out.

    Returns:
        Hits, best first.

    Raises:
        psycopg.Error: If the query fails.
    """
    params = {"vector": vector, "top_k": top_k, "excluded": list(excluded)}
    return [Hit(*row) for row in connection.execute(SEARCH, params).fetchall()]


def embed_queries(queries: list[str], threads: int) -> list[tuple[str, float]]:
    """Embed queries one at a time, as a server would.

    Args:
        queries: Question strings.
        threads: CPU threads for the model.

    Returns:
        For each query, its vector literal and the embedding time in seconds.
    """
    from ingest.embedder.encoder import QwenEncoder
    from ingest.embedder.queries import DEFAULT_TASK
    from ingest.embedder.store import EmbeddingSettings

    settings = EmbeddingSettings(
        model_id="Qwen/Qwen3-Embedding-0.6B",
        dimension=1024,
        dtype="float32",
        max_length=4096,
        role="document",
    )
    encoder = QwenEncoder.load(settings, threads)
    encoder.encode_queries(["warm-up"], DEFAULT_TASK)
    results = []
    for query in queries:
        start = time.perf_counter()
        vector = encoder.encode_queries([query], DEFAULT_TASK)[0]
        seconds = time.perf_counter() - start
        results.append((f"[{','.join(map(repr, vector.tolist()))}]", seconds))
    return results


def main() -> None:
    """Embed each query, search, and print hits with timings."""
    parser = argparse.ArgumentParser(prog="python -m vectorstore.search")
    parser.add_argument("--query", action="append", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--exclude-doc-type", action="append", default=["release_notes"]
    )
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    embedded = embed_queries(args.query, args.threads)
    conninfo = make_conninfo("", **connection_settings())
    with psycopg.connect(conninfo) as connection:
        for query, (vector, embed_seconds) in zip(args.query, embedded, strict=True):
            timings = []
            for _ in range(TIMING_RUNS):
                start = time.perf_counter()
                hits = search(connection, vector, args.top_k, args.exclude_doc_type)
                timings.append(time.perf_counter() - start)
            print(f"\n{query}")
            print(
                f"embed {embed_seconds * 1000:.0f} ms, "
                f"search median {statistics.median(timings) * 1000:.1f} ms"
            )
            for rank, hit in enumerate(hits, start=1):
                print(f"  {rank}. {hit.score:.3f} {hit.chunk_id} ({hit.doc_type})")


if __name__ == "__main__":
    main()

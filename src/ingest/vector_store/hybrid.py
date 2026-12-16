"""Hybrid search with Reciprocal Rank Fusion, compared with vector search on the probes.

Run with ``python -m ingest.vectorstore.hybrid``.
"""

import argparse
import re
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass

import psycopg
from psycopg.conninfo import make_conninfo

from ingest.vector_store.__main__ import connection_settings
from ingest.vector_store.search import embed_queries

DEFAULT_EXCLUDED = ("release_notes", "bibliography")
CANDIDATES = 50
RRF_K = 60

# Keyword terms are ORed: requiring all of them would fail on full questions.
HYBRID = """
WITH query AS (
    SELECT replace(plainto_tsquery('english', %(text)s)::text, '&', '|')::tsquery
        || replace(plainto_tsquery('simple', %(identifiers)s)::text, '&', '|')::tsquery AS terms
),
by_vector AS (
    SELECT content_hash,
           row_number() OVER (ORDER BY embedding <=> %(vector)s::vector, chunk_id) AS position
    FROM chunks
    WHERE doc_type <> ALL(%(excluded)s::text[])
    ORDER BY position
    LIMIT %(candidates)s
),
by_keyword AS (
    SELECT content_hash,
           row_number() OVER (ORDER BY ts_rank_cd(search, terms, 1) DESC, chunk_id) AS position
    FROM chunks, query
    WHERE search @@ terms AND doc_type <> ALL(%(excluded)s::text[])
    ORDER BY position
    LIMIT %(candidates)s
),
fused AS (
    SELECT content_hash,
           v.position AS vector_rank,
           k.position AS keyword_rank,
           coalesce(1.0 / (%(rrf_k)s + v.position), 0)
             + coalesce(1.0 / (%(rrf_k)s + k.position), 0) AS score
    FROM by_vector v FULL JOIN by_keyword k USING (content_hash)
)
SELECT chunk_id, score::float8, vector_rank, keyword_rank, embed_text
FROM fused JOIN chunks USING (content_hash)
ORDER BY score DESC, vector_rank NULLS LAST, chunk_id
LIMIT %(top_k)s
"""


@dataclass(frozen=True)
class FusedHit:
    """One fused search result.

    Attributes:
        chunk_id: Chunk identifier.
        score: Reciprocal rank fusion score.
        vector_rank: Position in the vector list, or None.
        keyword_rank: Position in the keyword list, or None.
        embed_text: Breadcrumb and body of the chunk.
    """

    chunk_id: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    embed_text: str


def identifiers(query: str) -> str:
    """Pick out words that stemming would damage, such as ``work_mem`` or ``--no-owner``.

    Args:
        query: Question string.

    Returns:
        The words containing an underscore or starting with a dash, space separated.
    """
    return " ".join(re.findall(r"(?<!\S)(?:--?\w[\w-]*|\w*_[\w.]*\w)", query))


def hybrid_search(
    connection: psycopg.Connection,
    vector: str,
    query: str,
    top_k: int,
    excluded: Sequence[str] = DEFAULT_EXCLUDED,
) -> list[FusedHit]:
    """Fuse vector and keyword rankings.

    Args:
        connection: Open database connection.
        vector: Query embedding as a pgvector text literal.
        query: Question for keyword search; empty gives vector-only ranking.
        top_k: Number of results.
        excluded: Document types to leave out.

    Returns:
        Hits, best first.

    Raises:
        psycopg.Error: If the query fails.
    """
    params = {
        "vector": vector,
        "text": query,
        "identifiers": identifiers(query),
        "excluded": list(excluded),
        "candidates": CANDIDATES,
        "rrf_k": RRF_K,
        "top_k": top_k,
    }
    return [FusedHit(*row) for row in connection.execute(HYBRID, params).fetchall()]


def literal_rank(hits: list[FusedHit], literal: str) -> int | None:
    """Find the first hit whose text contains a literal.

    Args:
        hits: Ranked hits.
        literal: Text to look for, case-insensitive.

    Returns:
        The 1-based rank, or None.
    """
    needle = literal.lower()
    return next(
        (rank for rank, hit in enumerate(hits, 1) if needle in hit.embed_text.lower()),
        None,
    )


def main() -> None:
    """Run the embedding-stage probes through vector-only and hybrid search."""
    from ingest.embedder.smoke import DEFAULT_PROBES

    parser = argparse.ArgumentParser(prog="python -m ingest.vectorstore.hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    embedded = embed_queries([probe.query for probe in DEFAULT_PROBES], args.threads)
    timings = []
    with psycopg.connect(make_conninfo("", **connection_settings())) as connection:
        for probe, (vector, _) in zip(DEFAULT_PROBES, embedded, strict=True):
            plain = hybrid_search(connection, vector, "", args.top_k)
            start = time.perf_counter()
            fused = hybrid_search(connection, vector, probe.query, args.top_k)
            timings.append(time.perf_counter() - start)
            print(f"\nQ: {probe.query}")
            if probe.literal:
                print(
                    f"  literal {probe.literal!r}: vector rank "
                    f"{literal_rank(plain, probe.literal)}, hybrid rank "
                    f"{literal_rank(fused, probe.literal)}"
                )
            print(f"  vector: {', '.join(hit.chunk_id for hit in plain)}")
            for rank, hit in enumerate(fused, 1):
                print(
                    f"  {rank}. {hit.chunk_id} (v={hit.vector_rank}, k={hit.keyword_rank})"
                )
    print(f"\nhybrid search median {statistics.median(timings) * 1000:.1f} ms")


if __name__ == "__main__":
    main()

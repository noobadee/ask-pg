"""Acceptance check for the embedding stage: vector integrity plus a retrieval smoke test.

Usage:
    uv run python -m embedder.smoke --chunks src/out/chunks.jsonl --db src/out/embeddings.sqlite
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ingest.embedder.batching import EmbedItem, load_items
from ingest.embedder.store import EmbeddingSettings, EmbeddingStore

NORM_TOLERANCE = 1e-3
LABEL_WIDTH = 110


@dataclass(frozen=True)
class Probe:
    """A search query, optionally with a literal that a relevant passage must contain.

    Attributes:
        query: Query text.
        literal: Case-insensitive text expected in a relevant passage, or None.
    """

    query: str
    literal: str | None = None


DEFAULT_PROBES = (
    Probe("How do I increase the memory used for sorting and hash tables?", "work_mem"),
    Probe("work_mem", "work_mem"),
    Probe("pg_dump --no-owner", "--no-owner"),
    Probe("What is the difference between VACUUM and VACUUM FULL?", "VACUUM FULL"),
    Probe("How do I create a partial index?", "partial index"),
    Probe("What does SQLSTATE 23505 mean?", "23505"),
    Probe("How do I set up streaming replication?", "primary_conninfo"),
    Probe("ALTER TABLE ADD COLUMN syntax", "ADD COLUMN"),
    Probe("What is MVCC?", "MVCC"),
    Probe("similarity threshold for pg_trgm", "pg_trgm.similarity_threshold"),
)


@dataclass(frozen=True)
class SearchHit:
    """One ranked search result.

    Attributes:
        rank: 1-based rank.
        score: Cosine similarity with the query.
        item: The matching chunk.
    """

    rank: int
    score: float
    item: EmbedItem

    @property
    def label(self) -> str:
        """First line of the embedded text: breadcrumb and section."""
        return self.item.text.split("\n", 1)[0]


@dataclass(frozen=True)
class IntegrityReport:
    """Result of checking the stored vector matrix.

    Attributes:
        rows: Number of vectors checked.
        dimension: Vector length.
        missing: Selected chunks that have no stored vector.
        non_finite_rows: Rows containing NaN or infinity.
        max_norm_deviation: Largest ``abs(norm - 1)`` over all rows.
    """

    rows: int
    dimension: int
    missing: int
    non_finite_rows: int
    max_norm_deviation: float

    @property
    def ok(self) -> bool:
        """True if every chunk has a finite, unit-norm vector."""
        return (
            self.missing == 0
            and self.non_finite_rows == 0
            and self.max_norm_deviation <= NORM_TOLERANCE
        )


def build_matrix(
    items: list[EmbedItem], vectors: Mapping[str, np.ndarray]
) -> tuple[np.ndarray, list[EmbedItem]]:
    """Stack stored vectors into a matrix aligned with the items that have one.

    Args:
        items: Selected chunks.
        vectors: Stored vectors keyed by content hash.

    Returns:
        A tuple of (matrix of shape ``(n, dimension)``, the n items in row order).

    Raises:
        ValueError: If none of the items has a stored vector.
    """
    kept = [item for item in items if item.content_hash in vectors]
    if not kept:
        raise ValueError("no stored vectors match the selected chunks")
    return np.stack([vectors[item.content_hash] for item in kept]), kept


def check_integrity(matrix: np.ndarray, expected_rows: int) -> IntegrityReport:
    """Check that vectors are finite and unit-norm.

    Args:
        matrix: Stored vectors, one per row.
        expected_rows: Number of chunks that should have a vector.

    Returns:
        The integrity report.
    """
    finite = np.isfinite(matrix).all(axis=1)
    norms = np.linalg.norm(matrix[finite], axis=1)
    deviation = float(np.abs(norms - 1.0).max()) if norms.size else 0.0
    return IntegrityReport(
        rows=matrix.shape[0],
        dimension=matrix.shape[1],
        missing=expected_rows - matrix.shape[0],
        non_finite_rows=int((~finite).sum()),
        max_norm_deviation=deviation,
    )


def search(
    matrix: np.ndarray, items: list[EmbedItem], query_vector: np.ndarray, top_k: int
) -> list[SearchHit]:
    """Rank chunks by cosine similarity (vectors are unit-norm, so a dot product).

    Args:
        matrix: Chunk vectors, one per row, aligned with ``items``.
        items: Chunks in row order.
        query_vector: Unit-norm query vector.
        top_k: Number of results.

    Returns:
        Up to ``top_k`` hits, best first.
    """
    scores = matrix @ query_vector
    order = np.argsort(-scores)[:top_k]
    return [
        SearchHit(rank=rank, score=float(scores[index]), item=items[index])
        for rank, index in enumerate(order, start=1)
    ]


def literal_rank(hits: list[SearchHit], literal: str) -> int | None:
    """Find the best-ranked hit whose text contains a literal.

    Args:
        hits: Ranked hits.
        literal: Text to look for, case-insensitive.

    Returns:
        The 1-based rank of the first hit containing it, or None.
    """
    needle = literal.lower()
    for hit in hits:
        if needle in hit.item.text.lower():
            return hit.rank
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list, or None to use ``sys.argv``.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        prog="python -m embedder.smoke", description=__doc__
    )
    parser.add_argument("--chunks", type=Path, default=Path("src/out/chunks.jsonl"))
    parser.add_argument("--db", type=Path, default=Path("src/out/embeddings.sqlite"))
    parser.add_argument(
        "--exclude-doc-type",
        action="append",
        dest="exclude_doc_types",
        help="repeatable; defaults to release_notes, matching the embedding run",
    )
    parser.add_argument("--query", action="append", dest="queries", help="repeatable")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the integrity check and the search probes.

    Args:
        argv: Argument list, or None to use ``sys.argv``.

    Returns:
        Process exit code: 0 if integrity passes, 1 otherwise.
    """
    args = parse_args(argv)
    if not args.db.exists():
        print(f"Store not found: {args.db}")
        return 1
    exclude = frozenset(args.exclude_doc_types or ["release_notes"])
    items = load_items(args.chunks, exclude_doc_types=exclude)
    settings = EmbeddingSettings()
    with EmbeddingStore.open(args.db, settings) as store:
        vectors = store.get_many([item.content_hash for item in items])
    matrix, kept = build_matrix(items, vectors)
    report = check_integrity(matrix, expected_rows=len(items))
    print(
        f"integrity: {report.rows} vectors x {report.dimension} dims, "
        f"{report.missing} missing, {report.non_finite_rows} non-finite, "
        f"max norm deviation {report.max_norm_deviation:.2e}"
    )
    if not report.ok:
        print("Integrity check FAILED.")
        return 1

    # Imported here so the pure functions and tests work without loading torch.
    from ingest.embedder.encoder import QwenEncoder

    probes = (
        [Probe(query) for query in args.queries]
        if args.queries
        else list(DEFAULT_PROBES)
    )
    encoder = QwenEncoder.load(settings, args.threads)
    if encoder:
        query_vectors = encoder.encode_queries([probe.query for probe in probes])
    literal_total = 0
    literal_found = 0
    for probe, query_vector in zip(probes, query_vectors, strict=True):
        hits = search(matrix, kept, query_vector, args.top_k)
        note = ""
        if probe.literal is not None:
            literal_total += 1
            rank = literal_rank(hits, probe.literal)
            literal_found += rank is not None
            note = f"   [literal {probe.literal!r}: " + (
                f"rank {rank}]" if rank else "NOT in top-k]"
            )
        print(f"\nQ: {probe.query}{note}")
        for hit in hits:
            print(
                f"  {hit.rank}  {hit.score:.4f}  {hit.item.chunk_id:32} {hit.label[:LABEL_WIDTH]}"
            )
    if literal_total:
        print(f"\nliteral found in top-{args.top_k}: {literal_found}/{literal_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

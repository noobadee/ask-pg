"""Compare Cloudflare query vectors with the local model's vectors.

Run with the model weights offline and the Cloudflare variables loaded::

    HF_HUB_OFFLINE=1 uv run --env-file .env python -m evaluation.embedder_parity

Every query is embedded locally and through Cloudflare in each prompt mode.
The cosine similarity between the two vectors says how well the hosted model
reproduces the local one; values near 1.0 mean the vectors are interchangeable.
"""

import argparse
import math
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from app.cloudflare_embedder import PromptMode, load_cloudflare_embedder

DEFAULT_QUERIES = (
    "What is the difference between VACUUM and VACUUM FULL?",
    "How do I set up streaming replication?",
    "How do I create a partial index?",
    "What does the pg_dump --no-owner option do?",
    "How can I see how long a query takes in psql?",
    "How do I define a generated column?",
    "Which role attribute lets a user create databases?",
    "How do I insert rows into a table from a SELECT query?",
    "What is the default value of work_mem?",
    "How does MVCC handle concurrent updates?",
    "How do I grant read-only access to every table in a schema?",
    "What does the error 'deadlock detected' mean?",
)
ALL_MODES: tuple[PromptMode, ...] = ("instruction", "text")


def parse_vector(literal: str) -> list[float]:
    """Parse a pgvector text literal.

    Args:
        literal: Text such as ``[0.1,0.2,0.3]``.

    Returns:
        The numbers as floats.

    Raises:
        ValueError: If the text is not a bracketed list of numbers.
    """
    text = literal.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError(f"Not a vector literal: {text[:20]!r}")
    return [float(part) for part in text[1:-1].split(",")]


def cosine_similarity(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the cosine similarity of two vectors.

    Args:
        first: First vector.
        second: Second vector.

    Returns:
        A value between -1 and 1.

    Raises:
        ValueError: If the vectors differ in length or either has zero length.
    """
    if len(first) != len(second):
        raise ValueError(f"Length mismatch: {len(first)} versus {len(second)}")
    dot = sum(a * b for a, b in zip(first, second, strict=True))
    norms = math.sqrt(sum(a * a for a in first)) * math.sqrt(sum(b * b for b in second))
    if norms == 0.0:
        raise ValueError("Cannot compare a zero vector")
    return dot / norms


def read_queries(path: Path | None) -> list[str]:
    """Return the queries to test.

    Args:
        path: Text file with one query per line, or ``None`` for the built-in
            list.

    Returns:
        The non-empty queries.
    """
    if path is None:
        return list(DEFAULT_QUERIES)
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def measure_mode(
    mode: PromptMode,
    queries: Sequence[str],
    local_vectors: Sequence[list[float]],
) -> tuple[list[float], list[float]]:
    """Embed every query through Cloudflare and compare with the local vectors.

    Args:
        mode: Prompt mode to test.
        queries: Queries to embed.
        local_vectors: Local vector for each query, in the same order.

    Returns:
        Cosine similarities and request times in milliseconds.
    """
    embedder = load_cloudflare_embedder(mode=mode)
    similarities: list[float] = []
    timings_ms: list[float] = []
    for query, local in zip(queries, local_vectors, strict=True):
        started = time.perf_counter()
        remote = parse_vector(embedder.embed(query))
        timings_ms.append((time.perf_counter() - started) * 1000)
        similarities.append(cosine_similarity(local, remote))
        print(f"  {similarities[-1]:.4f}  {query}")
    return similarities, timings_ms


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparison and print a summary.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv``.

    Returns:
        0 if the best mode reaches the minimum mean cosine, otherwise 1.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries-file", type=Path, help="One query per line.")
    parser.add_argument("--mode", choices=[*ALL_MODES, "both"], default="both")
    parser.add_argument("--min-cosine", type=float, default=0.99)
    args = parser.parse_args(argv)

    # Imported here so the pure helpers above can be tested without loading torch.
    from app.embedder import load_local_embedder

    queries = read_queries(args.queries_file)
    modes = ALL_MODES if args.mode == "both" else (args.mode,)
    local = load_local_embedder()
    local_vectors = [parse_vector(local.embed(query)) for query in queries]

    best_mean = -1.0
    for mode in modes:
        print(f"Mode: {mode}")
        similarities, timings_ms = measure_mode(mode, queries, local_vectors)
        mean = statistics.fmean(similarities)
        best_mean = max(best_mean, mean)
        print(
            f"  mean {mean:.4f}  min {min(similarities):.4f}  "
            f"median request {statistics.median(timings_ms):.0f} ms\n"
        )

    print(f"Best mean cosine {best_mean:.4f} (required {args.min_cosine})")
    return 0 if best_mean >= args.min_cosine else 1


if __name__ == "__main__":
    sys.exit(main())

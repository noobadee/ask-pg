"""Command line entry point: score retrieval against the eval set.

Usage:
    HF_HUB_OFFLINE=1 uv run --env-file .env python -m evaluation.retrieval_cli

    uv run --env-file .env python -m evaluation.retrieval_cli
        --eval-path <filepath> (e.g., src/evaluation/data/pg_18_rag_eval_50.jsonl)
        --split <development-or-holdout-or-all> (default to development)
        --include-needs-review (default to false)
        --top-k <value> (default is 5)
        --keywords (default to false)
        --embedder <local-or-cloudflare> (default to local)
        --output <file-path> (filepath, the extension is default to None)
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg.conninfo import make_conninfo

from app.embedder import QueryEmbedder
from app.embedders import EMBEDDER_KINDS, load_query_embedder
from evaluation.cases import EvalCaseError, Split, load_cases
from evaluation.retrieval_metrics import DEFAULT_KS, summarize, summarize_by
from evaluation.retrieval_report import (
    format_late_hits,
    format_misses,
    format_summary_table,
)
from evaluation.retrieval_runner import Search, run_retrieval, write_scores
from ingest.vector_store.__main__ import connection_settings
from retrieval.retrieve.expand import expand
from retrieval.retrieve.retriever import RetrieverConfig, retrieve

DEFAULT_EVAL_PATH = Path(__file__).parent / "data" / "pg_18_rag_eval_50.jsonl"


@dataclass(frozen=True)
class RunOptions:
    """Parsed command line options."""

    eval_path: Path
    split: Split
    include_needs_review: bool
    top_k: int
    use_keywords: bool
    ks: tuple[int, ...]
    output: Path | None
    embedder: str = "local"


def parse_ks(text: str) -> tuple[int, ...]:
    """Parse a comma-separated list of cutoffs such as "1,3,5,10".

    Args:
        text: The command line value.

    Returns:
        The distinct cutoffs in ascending order.

    Raises:
        argparse.ArgumentTypeError: If a value is not a positive integer.
    """
    try:
        values = {int(part) for part in text.split(",")}
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a list of integers: {text!r}") from error
    if min(values) < 1:
        raise argparse.ArgumentTypeError("cutoffs must be at least 1")
    return tuple(sorted(values))


def parse_options(argv: Sequence[str] | None = None) -> RunOptions:
    """Parse command line arguments.

    Args:
        argv: Arguments without the program name. Defaults to sys.argv.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description="Score retrieval on the eval set.")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument(
        "--split",
        choices=[split.value for split in Split],
        default=Split.DEVELOPMENT.value,
        help="holdout is for final measurements only (default: development)",
    )
    parser.add_argument("--include-needs-review", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--keywords", action="store_true", help="use keyword search")
    parser.add_argument("--embedder", choices=EMBEDDER_KINDS, default="local")
    parser.add_argument(
        "--ks",
        type=parse_ks,
        default=DEFAULT_KS,
        help="page cutoffs for the metrics, e.g. 1,3,5,10,20 (default: 1,3,5)",
    )
    parser.add_argument("--output", type=Path, default=None, help="write JSONL here")
    args = parser.parse_args(argv)
    return RunOptions(
        eval_path=args.eval_path,
        split=Split(args.split),
        include_needs_review=args.include_needs_review,
        top_k=args.top_k,
        use_keywords=args.keywords,
        ks=args.ks,
        output=args.output,
        embedder=args.embedder,
    )


def build_search(
    embedder: QueryEmbedder,
    connection: psycopg.Connection,
    config: RetrieverConfig,
) -> Search:
    """Build the same embed, retrieve and expand path that /ask uses.

    Args:
        embedder: Turns a question into a pgvector literal.
        connection: An open database connection.
        config: Retrieval settings.

    Returns:
        A function from a question to the returned passage URLs, best first.
    """

    def search(query: str) -> list[str]:
        vector = embedder.embed(query)
        hits = retrieve(connection, vector, query, config)
        return [passage.url for passage in expand(connection, hits)]

    return search


def main(argv: Sequence[str] | None = None) -> int:
    """Run the retrieval evaluation and print the report.

    Args:
        argv: Arguments without the program name. Defaults to sys.argv.

    Returns:
        Process exit code: 0 on success, 1 on a recoverable error.
    """
    options = parse_options(argv)
    try:
        cases = load_cases(
            options.eval_path,
            split=options.split,
            include_needs_review=options.include_needs_review,
        )
        embedder = load_query_embedder(options.embedder)
        config = RetrieverConfig(top_k=options.top_k, use_keywords=options.use_keywords)
        with psycopg.connect(make_conninfo(**connection_settings())) as connection:
            scores = run_retrieval(
                cases, build_search(embedder, connection, config), options.ks
            )
        if options.output is not None:
            write_scores(options.output, scores)
    except (EvalCaseError, OSError, ValueError, psycopg.Error) as error:
        print(f"Retrieval evaluation failed: {error}")
        return 1

    if not scores:
        print("No cases with gold sources were selected.")
        return 0

    by_id = {case.id: case for case in cases}
    print(
        f"split={options.split.value} needs_review="
        f"{'included' if options.include_needs_review else 'excluded'} "
        f"top_k={options.top_k} keywords={options.use_keywords} "
        f"cases={len(scores)}"
    )
    rows = {"all": summarize(scores)}
    rows.update(
        {
            f"bucket:{name}": summary
            for name, summary in summarize_by(
                scores, {cid: c.bucket.value for cid, c in by_id.items()}
            ).items()
        }
    )
    rows.update(
        {
            f"difficulty:{name}": summary
            for name, summary in summarize_by(
                scores, {cid: c.difficulty for cid, c in by_id.items()}
            ).items()
        }
    )
    print()
    print(format_summary_table(rows))
    print()
    gold_by_id = {cid: c.gold_sources for cid, c in by_id.items()}
    print(format_misses(scores, gold_by_id))
    print()
    print(format_late_hits(scores))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

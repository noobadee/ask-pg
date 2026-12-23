"""Score follow-up retrieval: alone, with the previous question, rewritten.

Usage:
    uv run --env-file .env python -m evaluation.follow_up_eval
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urldefrag

import psycopg
from psycopg.conninfo import make_conninfo

from app.embedders import EMBEDDER_KINDS, load_query_embedder
from app.follow_up import build_retrieval_query, rewrite_question
from app.generator import TextGenerator, load_anthropic_generator
from evaluation.retrieval_cli import build_search
from evaluation.retrieval_runner import Search
from ingest.vector_store.__main__ import connection_settings
from retrieval.retrieve.retriever import RetrieverConfig

CASES_PATH = Path(__file__).parent / "data" / "follow_up_cases.jsonl"
TOP_K = 5


@dataclass(frozen=True)
class FollowUpCase:
    """One follow-up question.

    Attributes:
        id: Case identifier.
        kind: "simple", "chain" or "switch".
        history: Earlier questions, oldest first.
        question: The follow-up.
        gold_sources: Pages that answer it.
    """

    id: str
    kind: str
    history: list[str]
    question: str
    gold_sources: list[str]


def load_follow_up_cases(path: Path) -> list[FollowUpCase]:
    """Read cases from a JSONL file.

    Args:
        path: The cases file.

    Returns:
        The cases in file order.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If a line is not valid JSON.
        TypeError: If a line has missing or unknown fields.
    """

    lines = path.read_text(encoding="utf-8").splitlines()
    return [FollowUpCase(**json.loads(line)) for line in lines if line.strip()]


def first_gold_rank(urls: Sequence[str], gold: Sequence[str]) -> int | None:
    """Find the rank of the first gold page, counting each page once.

    Args:
        urls: Retrieved passage URLs, best first.
        gold: Gold page URLs.

    Returns:
        The 1-based page rank, or None if no gold page was retrieved.
    """

    pages = dict.fromkeys(urldefrag(url).url for url in urls)
    return next((rank for rank, page in enumerate(pages, 1) if page in gold), None)


def score_case(
    case: FollowUpCase, search: Search, generator: TextGenerator
) -> tuple[list[int | None], str]:
    """Search for a case in all three ways.

    Args:
        case: The case.
        search: Maps a query to passage URLs.
        generator: Rewrites the follow-up.

    Returns:
        The gold ranks (alone, with previous, rewritten) and the rewrite.
    """

    history = [(question, "") for question in case.history]
    rewritten = rewrite_question(case.question, history, generator)
    queries = (
        case.question,
        build_retrieval_query(case.question, history),
        rewritten,
    )
    ranks = [first_gold_rank(search(query), case.gold_sources) for query in queries]
    return ranks, rewritten


def main(argv: Sequence[str] | None = None) -> None:
    """Run the cases and print one line per case.

    Args:
        argv: Arguments without the program name. Defaults to sys.argv.
    """

    parser = argparse.ArgumentParser(description="Score follow-up retrieval.")
    parser.add_argument("--embedder", choices=EMBEDDER_KINDS, default="cloudflare")
    args = parser.parse_args(argv)
    cases = load_follow_up_cases(CASES_PATH)
    embedder = load_query_embedder(args.embedder)
    generator = load_anthropic_generator()
    config = RetrieverConfig(top_k=TOP_K, use_keywords=False)
    hits = [0, 0, 0]
    with psycopg.connect(make_conninfo(**connection_settings())) as connection:
        search = build_search(embedder, connection, config)
        print("id   kind    alone  previous  rewrite  rewritten question")
        for case in cases:
            ranks, rewritten = score_case(case, search, generator)
            alone, previous, rewrite = (rank or "miss" for rank in ranks)
            print(
                f"{case.id}  {case.kind:<7} {alone!s:<6} {previous!s:<9} "
                f"{rewrite!s:<8} {rewritten}"
            )
            hits = [total + (rank is not None) for total, rank in zip(hits, ranks)]
    total = len(cases)
    print(
        f"found: alone {hits[0]}/{total}, previous {hits[1]}/{total}, "
        f"rewrite {hits[2]}/{total}"
    )


if __name__ == "__main__":
    main()

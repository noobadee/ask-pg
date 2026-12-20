"""Tests for the retrieval runner and the command line glue."""

import argparse
import json
from pathlib import Path
from typing import cast

import psycopg
import pytest

from evaluation import retrieval_cli
from evaluation.cases import Bucket, EvalCase, ExpectedBehavior, Split
from evaluation.retrieval_cli import build_search, parse_ks, parse_options
from evaluation.retrieval_metrics import score_case
from evaluation.retrieval_runner import run_retrieval, write_scores
from retrieval.retrieve.retriever import RetrieverConfig

VACUUM = "https://www.postgresql.org/docs/18/sql-vacuum.html"
OTHER = "https://www.postgresql.org/docs/18/sql-analyze.html"


def make_case(
    case_id: str,
    gold: tuple[str, ...] = (VACUUM,),
    behavior: ExpectedBehavior = ExpectedBehavior.ANSWER,
) -> EvalCase:
    """Build a minimal eval case."""
    return EvalCase(
        id=case_id,
        bucket=Bucket.REAL,
        category="maintenance",
        difficulty="easy",
        expected_behavior=behavior,
        holdout=False,
        question=f"question for {case_id}",
        reference_answer="answer",
        gold_sources=gold,
        provenance="test",
        source_url="",
        needs_review=False,
    )


def test_run_retrieval_scores_cases_in_order() -> None:
    cases = [make_case("R01"), make_case("R02")]
    results = {"question for R01": [VACUUM], "question for R02": [OTHER]}

    scores = run_retrieval(cases, lambda query: results[query], ks=(1,))

    assert [score.case_id for score in scores] == ["R01", "R02"]
    assert [score.hits for score in scores] == [(True,), (False,)]


def test_run_retrieval_skips_cases_without_gold_sources() -> None:
    cases = [
        make_case("A06", gold=(), behavior=ExpectedBehavior.ABSTAIN),
        make_case("R01"),
    ]
    queries: list[str] = []

    def search(query: str) -> list[str]:
        queries.append(query)
        return [VACUUM]

    scores = run_retrieval(cases, search)

    assert [score.case_id for score in scores] == ["R01"]
    assert queries == ["question for R01"]


def test_run_retrieval_skips_clarify_cases_even_with_gold_sources() -> None:
    cases = [make_case("A11", behavior=ExpectedBehavior.CLARIFY), make_case("R01")]

    scores = run_retrieval(cases, lambda query: [VACUUM])

    assert [score.case_id for score in scores] == ["R01"]


def test_write_scores_writes_one_json_line_per_case(tmp_path: Path) -> None:
    scores = [
        score_case("R01", [VACUUM], [OTHER, VACUUM], ks=(1,)),
        score_case("R02", [VACUUM], [OTHER], ks=(1,)),
    ]
    path = tmp_path / "nested" / "run.jsonl"

    write_scores(path, scores)

    records = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    assert records[0]["case_id"] == "R01"
    assert records[0]["first_gold_rank"] == 2
    assert records[0]["ranked_pages"] == [OTHER, VACUUM]
    assert records[1]["first_gold_rank"] is None


def test_parse_options_defaults_to_development_split() -> None:
    options = parse_options([])

    assert options.split is Split.DEVELOPMENT
    assert options.include_needs_review is False
    assert options.top_k == 5
    assert options.use_keywords is False
    assert options.ks == (1, 3, 5)
    assert options.output is None


def test_parse_ks_sorts_and_deduplicates() -> None:
    assert parse_ks("10, 1,5,5") == (1, 5, 10)


@pytest.mark.parametrize("text", ["", "a,b", "0,3", "-1"])
def test_parse_ks_rejects_bad_values(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        parse_ks(text)


def test_parse_options_reads_ks() -> None:
    assert parse_options(["--ks", "1,10,20"]).ks == (1, 10, 20)


def test_parse_options_reads_flags(tmp_path: Path) -> None:
    out = tmp_path / "run.jsonl"

    options = parse_options(
        [
            "--split",
            "holdout",
            "--include-needs-review",
            "--top-k",
            "8",
            "--keywords",
            "--output",
            str(out),
        ]
    )

    assert options.split is Split.HOLDOUT
    assert options.include_needs_review is True
    assert options.top_k == 8
    assert options.use_keywords is True
    assert options.output == out


def test_parse_options_rejects_unknown_split() -> None:
    with pytest.raises(SystemExit):
        parse_options(["--split", "everything"])


class FakeEmbedder:
    """Records the queries it was asked to embed."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed(self, query: str) -> str:
        self.queries.append(query)
        return "[0.1,0.2]"


class FakePassage:
    """Minimal stand-in for a Passage."""

    def __init__(self, url: str) -> None:
        self.url = url


def test_build_search_embeds_retrieves_and_expands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, object] = {}

    def fake_retrieve(connection: object, vector: str, query: str, config: object):
        calls["retrieve"] = (connection, vector, query, config)
        return ["hit"]

    def fake_expand(connection: object, hits: list[str]):
        calls["expand"] = (connection, hits)
        return [FakePassage(VACUUM), FakePassage(OTHER)]

    monkeypatch.setattr(retrieval_cli, "retrieve", fake_retrieve)
    monkeypatch.setattr(retrieval_cli, "expand", fake_expand)
    embedder = FakeEmbedder()
    connection = cast(psycopg.Connection, object())
    config = RetrieverConfig()

    search = build_search(embedder, connection, config)
    urls = search("how do I vacuum?")

    assert urls == [VACUUM, OTHER]
    assert embedder.queries == ["how do I vacuum?"]
    assert calls["retrieve"] == (connection, "[0.1,0.2]", "how do I vacuum?", config)
    assert calls["expand"] == (connection, ["hit"])

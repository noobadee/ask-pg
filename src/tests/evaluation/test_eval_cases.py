"""Tests for the evaluation case loader."""

import json
from pathlib import Path

import pytest

from evaluation.cases import (
    Bucket,
    EvalCaseError,
    ExpectedBehavior,
    Split,
    load_cases,
    parse_case,
)

GOLD = "https://www.postgresql.org/docs/18/sql-vacuum.html"


def make_raw(**overrides: object) -> dict[str, object]:
    """Build a valid raw case, with selected fields overridden."""
    raw: dict[str, object] = {
        "id": "R01",
        "bucket": "real",
        "category": "maintenance",
        "difficulty": "easy",
        "expected_behavior": "answer",
        "holdout": False,
        "question": "How do I reclaim space?",
        "reference_answer": "Use VACUUM FULL.",
        "gold_sources": [GOLD],
        "provenance": "hand-written",
        "source_url": "",
        "needs_review": False,
    }
    raw.update(overrides)
    return raw


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    """Write rows as a JSONL file and return its path."""
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_parse_case_builds_typed_case() -> None:
    case = parse_case(make_raw(), "line 1")

    assert case.id == "R01"
    assert case.bucket is Bucket.REAL
    assert case.expected_behavior is ExpectedBehavior.ANSWER
    assert case.gold_sources == (GOLD,)
    assert case.has_gold_sources is True


def test_parse_case_allows_abstain_without_gold_sources() -> None:
    raw = make_raw(expected_behavior="abstain", gold_sources=[])

    case = parse_case(raw, "line 1")

    assert case.has_gold_sources is False


def test_parse_case_rejects_answer_without_gold_sources() -> None:
    with pytest.raises(EvalCaseError, match="no gold_sources"):
        parse_case(make_raw(gold_sources=[]), "line 4")


def test_parse_case_rejects_missing_field() -> None:
    raw = make_raw()
    del raw["question"]

    with pytest.raises(EvalCaseError, match="missing fields: question"):
        parse_case(raw, "line 2")


def test_parse_case_rejects_unknown_field() -> None:
    with pytest.raises(EvalCaseError, match="unknown fields: extra"):
        parse_case(make_raw(extra=1), "line 2")


def test_parse_case_rejects_unknown_bucket() -> None:
    with pytest.raises(EvalCaseError, match="line 3"):
        parse_case(make_raw(bucket="imaginary"), "line 3")


def test_parse_case_rejects_wrong_types() -> None:
    with pytest.raises(EvalCaseError, match="'holdout' must be true or false"):
        parse_case(make_raw(holdout="yes"), "line 1")
    with pytest.raises(EvalCaseError, match="list of strings"):
        parse_case(make_raw(gold_sources=GOLD), "line 1")


def test_parse_case_rejects_blank_question_and_non_object() -> None:
    with pytest.raises(EvalCaseError, match="empty question"):
        parse_case(make_raw(question="   "), "line 1")
    with pytest.raises(EvalCaseError, match="JSON object"):
        parse_case(["not", "an", "object"], "line 1")


@pytest.mark.parametrize(
    ("behavior", "gold", "expected"),
    [
        ("answer", [GOLD], True),
        ("answer-with-caveat", [GOLD], True),
        ("correct-premise", [GOLD], True),
        ("clarify", [GOLD], False),
        ("abstain", [], False),
        ("refuse", [], False),
    ],
)
def test_expects_retrieval(behavior: str, gold: list[str], expected: bool) -> None:
    raw = make_raw(expected_behavior=behavior, gold_sources=gold)

    assert parse_case(raw, "line 1").expects_retrieval is expected


@pytest.fixture
def eval_file(tmp_path: Path) -> Path:
    """A small file covering every split and review combination."""
    rows = [
        make_raw(id="D1"),
        make_raw(id="D2", needs_review=True),
        make_raw(id="H1", holdout=True),
        make_raw(id="H2", holdout=True, needs_review=True),
    ]
    return write_jsonl(tmp_path / "eval.jsonl", rows)


@pytest.mark.parametrize(
    ("split", "include_needs_review", "expected_ids"),
    [
        (Split.DEVELOPMENT, False, ["D1"]),
        (Split.DEVELOPMENT, True, ["D1", "D2"]),
        (Split.HOLDOUT, False, ["H1"]),
        (Split.HOLDOUT, True, ["H1", "H2"]),
        (Split.ALL, False, ["D1", "H1"]),
        (Split.ALL, True, ["D1", "D2", "H1", "H2"]),
    ],
)
def test_load_cases_filters(
    eval_file: Path,
    split: Split,
    include_needs_review: bool,
    expected_ids: list[str],
) -> None:
    cases = load_cases(
        eval_file, split=split, include_needs_review=include_needs_review
    )

    assert [case.id for case in cases] == expected_ids


def test_load_cases_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "eval.jsonl"
    path.write_text(
        json.dumps(make_raw(id="A")) + "\n\n" + json.dumps(make_raw(id="B")) + "\n",
        encoding="utf-8",
    )

    cases = load_cases(path, split=Split.ALL, include_needs_review=True)

    assert [case.id for case in cases] == ["A", "B"]


def test_load_cases_reports_duplicate_id(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "eval.jsonl", [make_raw(id="A"), make_raw(id="A")])

    with pytest.raises(EvalCaseError, match="duplicate id A.*line 1"):
        load_cases(path, split=Split.ALL, include_needs_review=True)


def test_load_cases_reports_invalid_json_with_line_number(tmp_path: Path) -> None:
    path = tmp_path / "eval.jsonl"
    path.write_text(json.dumps(make_raw()) + "\n{not json}\n", encoding="utf-8")

    with pytest.raises(EvalCaseError, match="line 2: invalid JSON"):
        load_cases(path, split=Split.ALL, include_needs_review=True)


def test_load_cases_validates_rows_outside_the_chosen_split(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "eval.jsonl",
        [make_raw(id="D1"), make_raw(id="H1", holdout=True, question="")],
    )

    with pytest.raises(EvalCaseError, match="H1"):
        load_cases(path, split=Split.DEVELOPMENT, include_needs_review=True)

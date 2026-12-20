"""Tests for the retrieval run comparison."""

import json
from pathlib import Path

import pytest

from evaluation.retrieval_compare import (
    Change,
    classify,
    compare_runs,
    format_comparison,
    main,
    read_ranks,
)


def write_run(path: Path, ranks: dict[str, int | None]) -> Path:
    """Write a run file in the format produced by write_scores."""
    lines = [
        json.dumps({"case_id": cid, "first_gold_rank": rank, "ranked_pages": []})
        for cid, rank in ranks.items()
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (None, None, Change.SAME),
        (2, 2, Change.SAME),
        (None, 3, Change.GAINED),
        (1, None, Change.LOST),
        (4, 2, Change.IMPROVED),
        (1, 3, Change.WORSE),
    ],
)
def test_classify(before: int | None, after: int | None, expected: Change) -> None:
    assert classify(before, after) is expected


def test_compare_runs_uses_shared_cases_in_baseline_order() -> None:
    baseline = {"R01": 1, "R02": None, "R03": 2}
    candidate = {"R03": 1, "R02": 4, "R09": 1}

    changes = compare_runs(baseline, candidate)

    assert [(c.case_id, c.kind) for c in changes] == [
        ("R02", Change.GAINED),
        ("R03", Change.IMPROVED),
    ]


def test_format_comparison_lists_changes_and_unshared_cases() -> None:
    changes = compare_runs(
        {"R01": 1, "R02": None, "R03": 2}, {"R01": 3, "R02": 2, "R03": 2}
    )

    text = format_comparison(
        changes, only_in_baseline=["R07"], only_in_candidate=["R09"]
    )

    lines = text.splitlines()
    assert lines[0] == "3 shared cases: 1 gained, 0 lost, 0 improved, 1 worse, 1 same"
    assert "worse: R01 (1 -> 3)" in lines
    assert "gained: R02 (miss -> 2)" in lines
    assert not any("R03" in line for line in lines)
    assert "only in baseline: R07" in lines
    assert "only in candidate: R09" in lines


def test_read_ranks_reads_ranks_and_misses(tmp_path: Path) -> None:
    path = write_run(tmp_path / "run.jsonl", {"R01": 2, "R02": None})

    assert read_ranks(path) == {"R01": 2, "R02": None}


def test_read_ranks_rejects_bad_lines(tmp_path: Path) -> None:
    bad_json = tmp_path / "a.jsonl"
    bad_json.write_text("{nope\n", encoding="utf-8")
    missing = tmp_path / "b.jsonl"
    missing.write_text('{"case_id": "R01"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSON"):
        read_ranks(bad_json)
    with pytest.raises(ValueError, match="needs case_id"):
        read_ranks(missing)


def test_main_prints_comparison(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = write_run(tmp_path / "base.jsonl", {"R01": 1, "R02": None})
    cand = write_run(tmp_path / "cand.jsonl", {"R01": 1, "R02": 3})

    code = main([str(base), str(cand)])

    assert code == 0
    assert "gained: R02 (miss -> 3)" in capsys.readouterr().out


def test_main_reports_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main([str(tmp_path / "nope.jsonl"), str(tmp_path / "also-nope.jsonl")])

    assert code == 1
    assert "Comparison failed" in capsys.readouterr().out

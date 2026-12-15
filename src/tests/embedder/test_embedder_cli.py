"""Tests for embedder.cli."""

from pathlib import Path

import pytest

from ingest.embedder.cli import ProgressPrinter, main, parse_args


def test_parse_args_defaults_match_benchmark_findings() -> None:
    args = parse_args([])

    assert args.dtype == "float32"
    assert args.threads == 8
    assert args.budget == 4096
    assert args.doc_types is None


def test_parse_args_collects_repeatable_filters() -> None:
    args = parse_args(
        ["--doc-type", "admin", "--doc-type", "tutorial", "--unit", "sql-vacuum"]
    )

    assert args.doc_types == ["admin", "tutorial"]
    assert args.unit_ids == ["sql-vacuum"]


def test_progress_printer_prints_once_per_percent_and_at_completion(
    capsys: pytest.CaptureFixture[str],
) -> None:
    printer = ProgressPrinter()

    printer(1, 1000, 1.0)
    printer(5, 1000, 2.0)
    printer(1000, 1000, 10.0)

    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert lines[-1].lstrip().startswith("100%")


def test_main_reports_no_match_without_loading_a_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text("", encoding="utf-8")

    code = main(["--chunks", str(chunks), "--db", str(tmp_path / "e.sqlite")])

    assert code == 1
    assert "No chunks match" in capsys.readouterr().out

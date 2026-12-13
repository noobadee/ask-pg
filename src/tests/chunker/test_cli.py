"""Tests for chunker.cli."""

import json
from pathlib import Path

import pytest

from ingest.chunker.cli import (
    build_parser,
    chunk_units,
    format_preview,
    format_summary,
    main,
    make_counter,
    size_histogram,
    write_chunks,
)
from ingest.chunker.models import Chunk, Unit
from ingest.chunker.packer import PackerConfig
from ingest.chunker.tokens import QwenTokenCounter, WhitespaceTokenCounter

GUC_MARKDOWN = (
    "<!-- id:rc -->\n\n# Resource\n\n## Memory\n\n"
    "- <!-- id:guc-work-mem -->**`work_mem` (`integer`)**\n\n  Sets memory for sorts.\n"
)
PLAIN_MARKDOWN = "<!-- id:intro -->\n\n# Intro\n\nSome plain text about databases.\n"


def record(unit_id: str, doc_type: str, markdown: str) -> dict[str, object]:
    """Build a units.jsonl record."""
    return {
        "id": unit_id,
        "url": f"https://x/{unit_id}.html",
        "doc_type": doc_type,
        "breadcrumb": f"Docs > {unit_id}",
        "parent_id": None,
        "markdown": markdown,
    }


@pytest.fixture
def units_file(tmp_path: Path) -> Path:
    """A units.jsonl with one GUC unit and one plain unit."""
    path = tmp_path / "units.jsonl"
    rows = [
        record("rc", "admin", GUC_MARKDOWN),
        record("intro", "intro", PLAIN_MARKDOWN),
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def make_chunk(chunk_id: str, tokens: int, guc: str | None = None) -> Chunk:
    """Build a Chunk with a given token count."""
    return Chunk(
        chunk_id=chunk_id,
        unit_id="u",
        parent_id=None,
        anchor_id="u",
        url="https://x/u.html",
        doc_type="admin",
        breadcrumb="B",
        text="body",
        embed_text="B\n\nbody",
        content_hash="h",
        token_count=tokens,
        oversized=False,
        guc_name=guc,
    )


def test_make_counter_known_and_unknown_names() -> None:
    assert isinstance(make_counter("whitespace"), WhitespaceTokenCounter)
    with pytest.raises(ValueError, match="unknown counter"):
        make_counter("nope")


def test_make_counter_qwen_uses_pretrained_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = WhitespaceTokenCounter()
    monkeypatch.setattr(
        QwenTokenCounter, "from_pretrained", classmethod(lambda cls: sentinel)
    )

    assert make_counter("qwen") is sentinel


def test_size_histogram_bins_and_omits_empty_bins() -> None:
    chunks = [
        make_chunk("a", 50),
        make_chunk("b", 100),
        make_chunk("c", 700),
        make_chunk("d", 5000),
    ]

    assert size_histogram(chunks) == {"<=100": 2, "<=800": 1, ">4000": 1}


def test_format_summary_mentions_counts_and_largest() -> None:
    chunks = [make_chunk("a", 50, guc="x"), make_chunk("b", 900)]

    summary = format_summary(chunks, unit_count=2)

    assert "2 chunks from 2 units (1 GUC chunks)" in summary
    assert "b (900)" in summary


def test_format_preview_shows_header_and_embedded_text() -> None:
    preview = format_preview([make_chunk("a", 7, guc="x")])

    assert "=== a | 7 tokens | url=https://x/u.html | guc=x" in preview
    assert "B\n\nbody" in preview


def test_chunk_units_routes_guc_and_plain_units() -> None:
    units = [
        Unit("rc", "https://x/rc.html", "admin", "Docs > rc", None, GUC_MARKDOWN),
        Unit(
            "intro",
            "https://x/intro.html",
            "intro",
            "Docs > intro",
            None,
            PLAIN_MARKDOWN,
        ),
    ]

    chunks = chunk_units(units, WhitespaceTokenCounter(), PackerConfig())

    assert [c.guc_name for c in chunks] == ["work_mem", None]


def test_write_chunks_round_trips_fields(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "chunks.jsonl"

    count = write_chunks([make_chunk("a", 5, guc="x")], path)

    row = json.loads(path.read_text(encoding="utf-8").strip())
    assert count == 1
    assert row["chunk_id"] == "a"
    assert row["guc_name"] == "x"
    assert row["command_names"] == []


def test_main_writes_chunks_and_prints_summary(
    units_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "chunks.jsonl"

    code = main([str(units_file), "--out", str(out), "--counter", "whitespace"])

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert code == 0
    assert [r["guc_name"] for r in rows] == ["work_mem", None]
    assert "2 chunks from 2 units" in capsys.readouterr().out


def test_main_filters_by_doc_type(units_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "chunks.jsonl"

    main(
        [
            str(units_file),
            "--out",
            str(out),
            "--counter",
            "whitespace",
            "--doc-type",
            "intro",
        ]
    )

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["unit_id"] for r in rows] == ["intro"]


def test_main_show_prints_chunks_and_writes_nothing(
    units_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "chunks.jsonl"

    code = main(
        [
            str(units_file),
            "--out",
            str(out),
            "--counter",
            "whitespace",
            "--unit",
            "rc",
            "--show",
        ]
    )

    assert code == 0
    assert "guc=work_mem" in capsys.readouterr().out
    assert not out.exists()


def test_main_show_without_unit_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as raised:
        main(["units.jsonl", "--show"])

    assert raised.value.code == 2


def test_main_returns_one_for_missing_file(tmp_path: Path) -> None:
    code = main([str(tmp_path / "absent.jsonl"), "--counter", "whitespace"])

    assert code == 1


def test_main_returns_one_for_invalid_limits(units_file: Path) -> None:
    code = main([str(units_file), "--counter", "whitespace", "--target-min", "5000"])

    assert code == 1


def test_parser_defaults_match_packer_config() -> None:
    args = build_parser().parse_args(["units.jsonl"])
    defaults = PackerConfig()

    assert (args.target_min, args.target_max, args.soft_max) == (
        defaults.target_min,
        defaults.target_max,
        defaults.soft_max,
    )
    assert args.counter == "qwen"

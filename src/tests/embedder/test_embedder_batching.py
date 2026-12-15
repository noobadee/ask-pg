"""Tests for embedder.batching."""

import json
from pathlib import Path

import pytest

from ingest.embedder.batching import EmbedItem, build_batches, load_items, sample_evenly


def make_items(token_counts: list[int]) -> list[EmbedItem]:
    """Build items whose ids are zero-padded positions."""
    return [
        EmbedItem(f"u:{i:03d}", f"text {i}", count, f"hash{i}")
        for i, count in enumerate(token_counts)
    ]


def chunk_record(
    chunk_id: str, doc_type: str = "admin", unit_id: str = "u"
) -> dict[str, object]:
    """Build a minimal chunk record as written by the chunker."""
    return {
        "chunk_id": chunk_id,
        "unit_id": unit_id,
        "doc_type": doc_type,
        "embed_text": f"text of {chunk_id}",
        "token_count": 7,
        "content_hash": f"hash-{chunk_id}",
    }


def write_jsonl(path: Path, lines: list[str]) -> None:
    """Write raw lines to a file."""
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_items_reads_required_fields(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    record = chunk_record("a:000") | {
        "embed_text": "hello",
        "token_count": 3,
        "extra": 1,
    }
    write_jsonl(path, [json.dumps(record), ""])

    items = load_items(path)

    assert items == [EmbedItem("a:000", "hello", 3, "hash-a:000")]


def test_load_items_filters_by_doc_type_exclusion_and_unit(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    records = [
        chunk_record("a:000", doc_type="admin", unit_id="a"),
        chunk_record("b:000", doc_type="release_notes", unit_id="b"),
        chunk_record("c:000", doc_type="sql_command", unit_id="c"),
    ]
    write_jsonl(path, [json.dumps(record) for record in records])

    included = load_items(path, doc_types=frozenset({"admin", "sql_command"}))
    excluded = load_items(path, exclude_doc_types=frozenset({"release_notes"}))
    by_unit = load_items(path, unit_ids=frozenset({"b"}))

    assert [item.chunk_id for item in included] == ["a:000", "c:000"]
    assert [item.chunk_id for item in excluded] == ["a:000", "c:000"]
    assert [item.chunk_id for item in by_unit] == ["b:000"]


def test_load_items_reports_invalid_json_with_line_number(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    write_jsonl(path, ["{not json"])

    with pytest.raises(ValueError, match=r":1: invalid JSON"):
        load_items(path)


def test_load_items_reports_missing_field(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    write_jsonl(
        path, [json.dumps({"chunk_id": "a:000", "doc_type": "admin", "unit_id": "a"})]
    )

    with pytest.raises(ValueError, match="missing field"):
        load_items(path)


def test_sample_evenly_spans_the_length_range() -> None:
    items = make_items(list(range(1, 101)))

    sample = sample_evenly(items, 5)

    counts = [item.token_count for item in sample]
    assert counts[0] == 1
    assert counts[-1] == 100
    assert counts == sorted(counts)
    assert len(set(counts)) == 5


def test_sample_evenly_returns_all_when_size_exceeds_items() -> None:
    items = make_items([30, 10, 20])

    sample = sample_evenly(items, 10)

    assert [item.token_count for item in sample] == [10, 20, 30]


def test_sample_evenly_size_one_returns_median() -> None:
    items = make_items([1, 2, 3, 4, 5])

    assert sample_evenly(items, 1)[0].token_count == 3


def test_sample_evenly_rejects_non_positive_size() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        sample_evenly(make_items([1]), 0)


def test_build_batches_respects_padded_token_budget() -> None:
    items = make_items([100, 100, 100, 300, 300, 900])

    batches = build_batches(items, max_batch_tokens=600)

    for batch in batches:
        longest = max(item.token_count for item in batch)
        assert len(batch) * longest <= 600 or len(batch) == 1
    assert sum(len(batch) for batch in batches) == len(items)


def test_build_batches_sorts_ascending_and_keeps_oversized_item_alone() -> None:
    items = make_items([5000, 10, 20])

    batches = build_batches(items, max_batch_tokens=1000)

    assert [[item.token_count for item in batch] for batch in batches] == [
        [10, 20],
        [5000],
    ]


def test_build_batches_empty_input_gives_no_batches() -> None:
    assert build_batches([], max_batch_tokens=100) == []


def test_build_batches_rejects_non_positive_budget() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        build_batches(make_items([1]), max_batch_tokens=0)

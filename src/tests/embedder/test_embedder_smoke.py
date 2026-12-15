"""Tests for embedder.smoke (pure functions only; no model is loaded)."""

from pathlib import Path

import numpy as np
import pytest

from ingest.embedder.batching import EmbedItem
from ingest.embedder.smoke import (
    SearchHit,
    build_matrix,
    check_integrity,
    literal_rank,
    main,
    parse_args,
    search,
)


def make_item(name: str, text: str | None = None) -> EmbedItem:
    return EmbedItem(f"u:{name}", text or f"Crumb > {name}\n\nbody", 5, f"hash-{name}")


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_build_matrix_keeps_item_order_and_drops_items_without_vectors() -> None:
    items = [make_item("a"), make_item("b"), make_item("c")]
    vectors = {"hash-c": unit(0, 1), "hash-a": unit(1, 0)}

    matrix, kept = build_matrix(items, vectors)

    assert [item.chunk_id for item in kept] == ["u:a", "u:c"]
    assert np.array_equal(matrix[1], vectors["hash-c"])


def test_build_matrix_raises_when_no_vectors_match() -> None:
    with pytest.raises(ValueError, match="no stored vectors"):
        build_matrix([make_item("a")], {})


def test_check_integrity_passes_for_unit_vectors() -> None:
    matrix = np.stack([unit(1, 0), unit(1, 1)])

    report = check_integrity(matrix, expected_rows=2)

    assert report.ok
    assert report.rows == 2
    assert report.dimension == 2


def test_check_integrity_flags_non_finite_bad_norm_and_missing_rows() -> None:
    matrix = np.stack([unit(1, 0), np.array([np.nan, 0.0]), np.array([3.0, 0.0])])

    report = check_integrity(matrix.astype(np.float32), expected_rows=4)

    assert not report.ok
    assert report.non_finite_rows == 1
    assert report.missing == 1
    assert report.max_norm_deviation == pytest.approx(2.0)


def test_search_ranks_by_cosine_and_respects_top_k() -> None:
    items = [make_item("x"), make_item("y"), make_item("z")]
    matrix = np.stack([unit(1, 0), unit(1, 1), unit(0, 1)])

    hits = search(matrix, items, unit(0, 1), top_k=2)

    assert [hit.item.chunk_id for hit in hits] == ["u:z", "u:y"]
    assert [hit.rank for hit in hits] == [1, 2]
    assert hits[0].score == pytest.approx(1.0)


def test_search_hit_label_is_first_line_of_embedded_text() -> None:
    hit = SearchHit(rank=1, score=0.5, item=make_item("a", "Crumb > Section\n\nbody"))

    assert hit.label == "Crumb > Section"


def test_literal_rank_is_case_insensitive_and_none_when_absent() -> None:
    hits = [
        SearchHit(1, 0.9, make_item("a", "nothing here")),
        SearchHit(2, 0.8, make_item("b", "Set Work_Mem to 64MB")),
    ]

    assert literal_rank(hits, "work_mem") == 2
    assert literal_rank(hits, "shared_buffers") is None


def test_parse_args_defaults() -> None:
    args = parse_args([])

    assert args.top_k == 5
    assert args.exclude_doc_types is None
    assert args.queries is None


def test_main_reports_missing_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["--db", str(tmp_path / "missing.sqlite")])

    assert code == 1
    assert "Store not found" in capsys.readouterr().out

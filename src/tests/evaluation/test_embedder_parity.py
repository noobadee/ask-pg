"""Tests for evaluation.embedder_parity helpers."""

import math
from pathlib import Path

import pytest

from evaluation.embedder_parity import (
    DEFAULT_QUERIES,
    cosine_similarity,
    parse_vector,
    read_queries,
)


def test_parse_vector_reads_literal() -> None:
    assert parse_vector(" [0.5,-1.25,3] ") == [0.5, -1.25, 3.0]


@pytest.mark.parametrize("text", ["0.1,0.2", "(0.1,0.2)", ""])
def test_parse_vector_rejects_non_literals(text: str) -> None:
    with pytest.raises(ValueError):
        parse_vector(text)


def test_cosine_of_identical_and_orthogonal_vectors() -> None:
    assert math.isclose(cosine_similarity([1.0, 2.0], [1.0, 2.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, abs_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0)


def test_cosine_ignores_scale() -> None:
    assert math.isclose(cosine_similarity([1.0, 1.0], [5.0, 5.0]), 1.0)


def test_cosine_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="mismatch"):
        cosine_similarity([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="zero"):
        cosine_similarity([0.0, 0.0], [1.0, 2.0])


def test_read_queries_defaults_and_file(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "queries.txt"
    path.write_text("first question\n\n  second question  \n", encoding="utf-8")

    # Act / Assert
    assert read_queries(None) == list(DEFAULT_QUERIES)
    assert read_queries(path) == ["first question", "second question"]

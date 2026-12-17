"""Tests for passage expansion, with a mocked database connection."""

from unittest.mock import MagicMock

import pytest

from retrieval.retrieve.expand import expand
from retrieval.retrieve.retriever import RetrievedChunk

ROWS = [("a", f"a:{i:03}", 100, f"body {i}") for i in range(5)]


def make_hit(index: int) -> RetrievedChunk:
    """Build a hit on one chunk of unit ``a``.

    Args:
        index: Chunk position in the unit.

    Returns:
        The hit.
    """
    return RetrievedChunk(
        f"a:{index:03}", "a", None, index, "guide", "url", "body", 0.1, 1, None
    )


def make_connection() -> MagicMock:
    """Build a connection that returns the unit's rows.

    Returns:
        The mocked connection.
    """
    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = ROWS
    return connection


@pytest.mark.parametrize(
    ("index", "max_tokens", "expected"),
    [
        (2, 500, (0, 1, 2, 3, 4)),
        (2, 300, (1, 2, 3)),
        (0, 300, (0, 1, 2)),
        (4, 200, (3, 4)),
        (2, 50, (2,)),
    ],
)
def test_expand_respects_the_budget(
    index: int, max_tokens: int, expected: tuple[int, ...]
) -> None:
    connection = make_connection()

    passages = expand(connection, [make_hit(index)], max_tokens)

    assert passages[0].chunk_ids == tuple(f"a:{i:03}" for i in expected)


def test_expand_merges_touching_passages_in_document_order() -> None:
    connection = make_connection()
    hits = [make_hit(4), make_hit(0), make_hit(2)]

    passages = expand(connection, hits, 100)

    assert [p.chunk_ids for p in passages] == [("a:004",), ("a:000",), ("a:002",)]


def test_expand_joins_neighbors_without_repeating_chunks() -> None:
    connection = make_connection()
    hits = [make_hit(3), make_hit(0), make_hit(1), make_hit(2)]

    passages = expand(connection, hits, 100)

    assert [p.chunk_ids for p in passages] == [tuple(f"a:{i:03}" for i in range(4))]


def test_expand_without_hits_skips_the_database() -> None:
    connection = make_connection()

    passages = expand(connection, [])

    assert passages == []
    connection.execute.assert_not_called()

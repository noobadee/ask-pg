"""Tests for the retriever, with a mocked database connection."""

from unittest.mock import MagicMock

import pytest

from retrieval.retrieve.retriever import RetrieverConfig, identifiers, retrieve

ROW = ("a:000", "a", None, 0, "guide", "https://example.org/a", "body", 0.5, 1, None)


def make_connection() -> MagicMock:
    """Build a connection that returns one row.

    Returns:
        The mocked connection.
    """
    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = [ROW]
    return connection


def test_retrieve_maps_rows_to_chunks() -> None:
    connection = make_connection()

    chunks = retrieve(connection, "[1.0]", "question")

    assert (chunks[0].chunk_id, chunks[0].text, chunks[0].url) == (
        "a:000",
        "body",
        "https://example.org/a",
    )


@pytest.mark.parametrize(
    ("use_keywords", "text", "names"),
    [(False, "", ""), (True, "set work_mem", "work_mem")],
)
def test_retrieve_passes_keywords_only_when_enabled(
    use_keywords: bool, text: str, names: str
) -> None:
    connection = make_connection()
    config = RetrieverConfig(use_keywords=use_keywords)

    retrieve(connection, "[1.0]", "set work_mem", config)

    params = connection.execute.call_args.args[1]
    assert (params["text"], params["identifiers"]) == (text, names)
    assert params["excluded"] == ["release_notes", "bibliography"]


def test_identifiers_keeps_options_and_underscored_names() -> None:
    query = "Does pg_dump --no-owner work?"

    result = identifiers(query)

    assert result == "pg_dump --no-owner"


@pytest.mark.parametrize("top_k", [0, 51])
def test_config_rejects_invalid_top_k(top_k: int) -> None:
    with pytest.raises(ValueError):
        RetrieverConfig(top_k=top_k)


def test_config_rejects_negative_rrf_k() -> None:
    with pytest.raises(ValueError):
        RetrieverConfig(rrf_k=-1)

"""Tests for embedder.queries."""

import pytest

from ingest.embedder.queries import DEFAULT_TASK, format_query


def test_format_query_uses_model_card_layout_without_space_after_query() -> None:
    assert format_query("how to vacuum", task="T") == "Instruct: T\nQuery:how to vacuum"


def test_format_query_strips_whitespace_and_defaults_task() -> None:
    assert format_query("  work_mem \n") == f"Instruct: {DEFAULT_TASK}\nQuery:work_mem"


def test_format_query_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        format_query("   ")

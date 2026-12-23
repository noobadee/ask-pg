"""Tests for follow-up handling."""

from app.follow_up import build_retrieval_query, format_history
from app.prompt import build_prompt


def test_retrieval_query_without_history_is_the_question() -> None:
    assert build_retrieval_query("q", []) == "q"


def test_retrieval_query_adds_only_the_previous_question() -> None:
    history = [("first", "a"), ("second", "b")]

    assert build_retrieval_query("third", history) == "second\nthird"


def test_history_drops_citations_but_keeps_code() -> None:
    answer = "Use it [1][2]. `arr[1]`\n```sql\nSELECT a[2];\n```"

    block = format_history([("q", answer)])

    assert "Use it. `arr[1]`\n```sql\nSELECT a[2];\n```" in block


def test_prompt_without_history_has_no_history_block() -> None:
    assert build_prompt("q", []).user.startswith("<passages>")


def test_prompt_puts_history_before_passages() -> None:
    user = build_prompt("q2", [], [("q1", "a1")]).user

    assert user.index("<history>") < user.index("<passages>")

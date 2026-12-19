"""Unit tests for app.prompt."""

import pytest

from app.prompt import NO_ANSWER_MARKER, NO_ANSWER_MESSAGE, SYSTEM_PROMPT, build_prompt
from retrieval.retrieve.expand import Passage


def make_passage(number: int) -> Passage:
    """Build a passage whose fields encode its number."""
    return Passage(
        unit_id=f"unit-{number}",
        url=f"https://example.invalid/{number}",
        chunk_ids=(f"unit-{number}:000",),
        text=f"body {number}",
        token_count=10,
    )


def test_passages_are_numbered_from_one_in_order() -> None:
    passages = [make_passage(1), make_passage(2), make_passage(3)]

    prompt = build_prompt("What is MVCC?", passages)

    first = prompt.user.index('<passage number="1" page="unit-1">')
    second = prompt.user.index('<passage number="2" page="unit-2">')
    third = prompt.user.index('<passage number="3" page="unit-3">')
    assert first < second < third


def test_sources_follow_passage_order() -> None:
    passages = [make_passage(1), make_passage(2)]

    prompt = build_prompt("question", passages)

    assert prompt.sources == (
        "https://example.invalid/1",
        "https://example.invalid/2",
    )


def test_urls_are_not_in_the_prompt_text() -> None:
    prompt = build_prompt("question", [make_passage(1)])

    assert "https://example.invalid/1" not in prompt.user
    assert "https://example.invalid/1" not in prompt.system


def test_question_comes_after_passages_and_is_stripped() -> None:
    prompt = build_prompt("  What is MVCC?  \n", [make_passage(1)])

    assert prompt.user.endswith("Question: What is MVCC?")
    assert prompt.user.index("</passages>") < prompt.user.index("Question:")


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_empty_question_raises(question: str) -> None:
    with pytest.raises(ValueError):
        build_prompt(question, [make_passage(1)])


def test_no_passages_gives_no_passage_tags() -> None:
    prompt = build_prompt("question", [])

    assert "<passage " not in prompt.user
    assert prompt.sources == ()


def test_system_prompt_defines_the_refusal_marker() -> None:
    assert NO_ANSWER_MARKER in SYSTEM_PROMPT


def test_system_prompt_requires_a_bare_refusal() -> None:
    assert "and nothing else" in SYSTEM_PROMPT

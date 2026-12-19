"""Unit tests for app.answer."""

from collections.abc import Iterator

import pytest

from app.answer import Source, answer_question, extract_sources
from app.generator import GenerationError
from app.prompt import NO_ANSWER_MARKER, NO_ANSWER_MESSAGE
from retrieval.retrieve.expand import Passage


class FakeGenerator:
    """A TextGenerator that returns a canned response and records calls."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.response

    def stream(self, system: str, user: str) -> Iterator[str]:
        yield self.response


def make_passage(number: int) -> Passage:
    """Build a passage whose fields encode its number."""
    return Passage(
        unit_id=f"unit-{number}",
        url=f"https://example.invalid/{number}",
        chunk_ids=(f"unit-{number}:000",),
        text=f"body {number}",
        token_count=10,
    )


def test_no_passages_skips_the_model() -> None:
    generator = FakeGenerator("should not be used")

    result = answer_question("What is MVCC?", [], generator)

    assert result.text == NO_ANSWER_MESSAGE
    assert result.answered is False
    assert result.sources == ()
    assert generator.calls == []


def test_answer_collects_cited_sources_in_order_without_duplicates() -> None:
    passages = [make_passage(1), make_passage(2), make_passage(3)]
    generator = FakeGenerator("Use X [3]. Also Y [1][3].")

    result = answer_question("question", passages, generator)

    assert result.answered is True
    assert result.sources == (
        Source(number=3, url="https://example.invalid/3"),
        Source(number=1, url="https://example.invalid/1"),
    )


def test_prompt_is_passed_to_the_generator() -> None:
    generator = FakeGenerator("Answer [1].")

    answer_question("What is MVCC?", [make_passage(1)], generator)

    system, user = generator.calls[0]
    assert "PostgreSQL" in system
    assert "body 1" in user
    assert user.endswith("Question: What is MVCC?")


def test_marker_reply_becomes_the_standard_refusal() -> None:
    generator = FakeGenerator(NO_ANSWER_MARKER)

    result = answer_question("question", [make_passage(1)], generator)

    assert result.text == NO_ANSWER_MESSAGE
    assert result.answered is False
    assert result.sources == ()


def test_marker_followed_by_extra_text_is_still_a_refusal() -> None:
    generator = FakeGenerator(f"{NO_ANSWER_MARKER}\nThe passages cover [1].")

    result = answer_question("question", [make_passage(1)], generator)

    assert result.text == NO_ANSWER_MESSAGE
    assert result.answered is False
    assert result.sources == ()


def test_response_text_is_stripped() -> None:
    generator = FakeGenerator("\n  Answer [1].  \n")

    result = answer_question("question", [make_passage(1)], generator)

    assert result.text == "Answer [1]."


def test_empty_model_response_raises() -> None:
    generator = FakeGenerator("   ")

    with pytest.raises(GenerationError):
        answer_question("question", [make_passage(1)], generator)


def test_empty_question_raises_even_without_passages() -> None:
    with pytest.raises(ValueError):
        answer_question("  ", [], FakeGenerator("unused"))


@pytest.mark.parametrize("marker", ["[0]", "[4]", "[99]"])
def test_out_of_range_markers_are_ignored(marker: str) -> None:
    urls = [
        "https://example.invalid/1",
        "https://example.invalid/2",
        "https://example.invalid/3",
    ]

    assert extract_sources(f"Claim {marker}.", urls) == ()


def test_adjacent_markers_are_both_extracted() -> None:
    urls = ["https://example.invalid/1", "https://example.invalid/2"]

    result = extract_sources("Claim [1][2].", urls)

    assert [source.number for source in result] == [1, 2]

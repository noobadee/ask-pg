"""Unit tests for app.answer.stream_answer."""

from collections.abc import Iterator, Sequence

import pytest

from app.answer import AnswerEvent, Done, TextDelta, stream_answer
from app.generator import GenerationError
from app.prompt import NO_ANSWER_MARKER, NO_ANSWER_MESSAGE
from retrieval.retrieve.expand import Passage


class ChunkGenerator:
    """A TextGenerator that streams fixed chunks and counts stream calls."""

    def __init__(self, chunks: Sequence[str]) -> None:
        self.chunks = chunks
        self.stream_calls = 0

    def generate(self, system: str, user: str) -> str:
        return "".join(self.chunks)

    def stream(self, system: str, user: str) -> Iterator[str]:
        self.stream_calls += 1
        yield from self.chunks


class RaisingGenerator:
    """A TextGenerator whose stream fails after one chunk."""

    def generate(self, system: str, user: str) -> str:
        raise GenerationError("provider down")

    def stream(self, system: str, user: str) -> Iterator[str]:
        yield "Partial "
        raise GenerationError("provider down")


def make_passage(number: int) -> Passage:
    """Build a passage whose fields encode its number."""
    return Passage(
        unit_id=f"unit-{number}",
        url=f"https://example.invalid/{number}",
        chunk_ids=(f"unit-{number}:000",),
        text=f"body {number}",
        token_count=10,
    )


def run(chunks: Sequence[str]) -> list[AnswerEvent]:
    """Stream an answer to one passage built from fixed chunks."""
    generator = ChunkGenerator(chunks)
    return list(stream_answer("question", [make_passage(1)], generator))


def streamed_text(events: Sequence[AnswerEvent]) -> str:
    """Join the text of all delta events."""
    return "".join(e.text for e in events if isinstance(e, TextDelta))


def final(events: Sequence[AnswerEvent]) -> Done:
    """Return the last event, which must be Done."""
    last = events[-1]
    assert isinstance(last, Done)
    return last


def test_no_passages_skips_the_model() -> None:
    generator = ChunkGenerator(["unused"])

    events = list(stream_answer("question", [], generator))

    assert streamed_text(events) == NO_ANSWER_MESSAGE
    assert final(events).answer.answered is False
    assert generator.stream_calls == 0


def test_answer_streams_text_and_resolves_sources_at_the_end() -> None:
    events = run(["Use ", "X [1]", " now."])

    assert streamed_text(events) == "Use X [1] now."
    answer = final(events).answer
    assert answer.text == "Use X [1] now."
    assert answer.answered is True
    assert [source.number for source in answer.sources] == [1]


def test_marker_split_across_chunks_is_a_refusal() -> None:
    events = run([NO_ANSWER_MARKER[:3], NO_ANSWER_MARKER[3:]])

    assert streamed_text(events) == NO_ANSWER_MESSAGE
    assert final(events).answer.answered is False


def test_marker_followed_by_extra_text_never_leaks() -> None:
    events = run([f"{NO_ANSWER_MARKER}\n", "The passages cover [1]."])

    assert streamed_text(events) == NO_ANSWER_MESSAGE
    assert final(events).answer.sources == ()


def test_text_resembling_the_marker_is_released() -> None:
    events = run(["No, ", "you cannot [1]."])

    assert streamed_text(events) == "No, you cannot [1]."
    assert final(events).answer.answered is True


def test_leading_whitespace_is_dropped() -> None:
    events = run(["\n", "Answer [1]."])

    assert streamed_text(events) == "Answer [1]."


def test_short_reply_that_is_a_marker_prefix_is_flushed_at_the_end() -> None:
    events = run(["NO_AN"])

    assert streamed_text(events) == "NO_AN"
    assert final(events).answer.text == "NO_AN"


def test_empty_stream_raises() -> None:
    with pytest.raises(GenerationError):
        run(["  ", "\n"])


def test_generation_failure_propagates() -> None:
    events = stream_answer("question", [make_passage(1)], RaisingGenerator())

    assert next(events) == TextDelta("Partial ")
    with pytest.raises(GenerationError):
        next(events)

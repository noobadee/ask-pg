"""Answer a question from retrieved passages."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from app.follow_up import History
from app.generator import GenerationError, TextGenerator
from app.prompt import NO_ANSWER_MARKER, NO_ANSWER_MESSAGE, build_prompt
from retrieval.retrieve.expand import Passage

CITATION_PATTERN = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Source:
    """A documentation page cited in an answer.

    Attributes:
        number: Citation number as it appears in the answer text.
        url: Link to the documentation page.
    """

    number: int
    url: str


@dataclass(frozen=True)
class Answer:
    """A generated answer with its citations.

    Attributes:
        text: Answer text, with [N] citation markers.
        sources: Sources cited in the text, in order of first citation.
        answered: False when the passages did not answer the question.
    """

    text: str
    sources: tuple[Source, ...]
    answered: bool


@dataclass(frozen=True)
class TextDelta:
    """A piece of answer text to show as soon as it arrives.

    Attributes:
        text: The new text.
    """

    text: str


@dataclass(frozen=True)
class Done:
    """The final event of a streamed answer.

    Attributes:
        answer: The complete answer with its sources.
    """

    answer: Answer


type AnswerEvent = TextDelta | Done

REFUSAL = Answer(text=NO_ANSWER_MESSAGE, sources=(), answered=False)


def extract_sources(text: str, urls: Sequence[str]) -> tuple[Source, ...]:
    """Map the [N] markers in an answer to source URLs.

    Markers outside the range 1..len(urls) are ignored, and each number is
    reported once, in order of first appearance.

    Args:
        text: Answer text containing [N] markers.
        urls: Source URLs in passage order; marker N refers to urls[N - 1].

    Returns:
        The cited sources.
    """

    cited: dict[int, Source] = {}

    for match in CITATION_PATTERN.finditer(text):
        number = int(match.group(1))

        if 1 <= number <= len(urls) and number not in cited:
            cited[number] = Source(number=number, url=urls[number - 1])

    return tuple(cited.values())


def answer_question(
    question: str,
    passages: Sequence[Passage],
    generator: TextGenerator,
    history: History = (),
) -> Answer:
    """Generate a grounded answer from retrieved passages.

    Args:
        question: The user's question.
        passages: Retrieved passages, in the order they are numbered.
        generator: The text generation client.
        history: Earlier turns of the session, oldest first.

    Returns:
        The answer, its cited sources and whether the question was answered.

    Raises:
        ValueError: If the question is empty.
        GenerationError: If generation fails or returns no text.
    """

    prompt = build_prompt(question, passages, history)

    if not passages:
        return REFUSAL

    text = generator.generate(prompt.system, prompt.user).strip()

    if not text:
        raise GenerationError("The model returned an empty response")

    if text.startswith(NO_ANSWER_MARKER):
        return REFUSAL

    return Answer(
        text=text,
        sources=extract_sources(text, prompt.sources),
        answered=True,
    )


def stream_answer(
    question: str,
    passages: Sequence[Passage],
    generator: TextGenerator,
    history: History = (),
) -> Iterator[AnswerEvent]:
    """Stream a grounded answer as text deltas followed by a final event.

    The start of the reply is held back until it is clear whether it is the
    refusal marker, so the marker itself is never emitted. A refusal is sent
    as the standard message in a single delta.

    Args:
        question: The user's question.
        passages: Retrieved passages, in the order they are numbered.
        generator: The text generation client.
        history: Earlier turns of the session, oldest first.

    Yields:
        TextDelta events, then one Done event.

    Raises:
        ValueError: If the question is empty.
        GenerationError: If generation fails or returns no text.
    """

    prompt = build_prompt(question, passages, history)

    if not passages:
        yield TextDelta(NO_ANSWER_MESSAGE)
        yield Done(REFUSAL)
        return

    parts: list[str] = []
    pending = ""
    undecided = True

    # Returning early on a refusal drops the iterator, which closes the
    # provider stream.
    for chunk in generator.stream(prompt.system, prompt.user):
        if not undecided:
            parts.append(chunk)
            yield TextDelta(chunk)
            continue
        pending += chunk
        candidate = pending.lstrip()
        if candidate.startswith(NO_ANSWER_MARKER):
            yield TextDelta(NO_ANSWER_MESSAGE)
            yield Done(REFUSAL)
            return
        if NO_ANSWER_MARKER.startswith(candidate):
            continue
        undecided = False
        parts.append(candidate)
        yield TextDelta(candidate)

    candidate = pending.lstrip()

    if undecided and candidate:
        parts.append(candidate)
        yield TextDelta(candidate)

    text = "".join(parts).strip()

    if not text:
        raise GenerationError("The model returned an empty response")

    yield Done(
        Answer(
            text=text,
            sources=extract_sources(text, prompt.sources),
            answered=True,
        )
    )

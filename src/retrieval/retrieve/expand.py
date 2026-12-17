"""Small-to-big expansion: widen retrieved chunks to passages within their unit."""

from collections.abc import Sequence
from dataclasses import dataclass

import psycopg

from retrieval.retrieve.retriever import RetrievedChunk

DEFAULT_MAX_TOKENS = 2000

UNIT_CHUNKS = """
SELECT unit_id, chunk_id, token_count, text
FROM chunks
WHERE unit_id = ANY(%(units)s::text[])
ORDER BY unit_id, chunk_index
"""


@dataclass(frozen=True)
class UnitChunk:
    """One chunk of a unit.

    Attributes:
        chunk_id: Chunk identifier.
        token_count: Size of the chunk in tokens.
        text: Clean body.
    """

    chunk_id: str
    token_count: int
    text: str


@dataclass(frozen=True)
class Passage:
    """Consecutive chunks of one unit, ready for the LLM.

    Attributes:
        unit_id: Unit the passage comes from.
        url: Citation link of the best hit in the passage.
        chunk_ids: Chunks included, in document order.
        text: Joined bodies of those chunks.
        token_count: Sum of the chunk token counts.
    """

    unit_id: str
    url: str
    chunk_ids: tuple[str, ...]
    text: str
    token_count: int


@dataclass(frozen=True)
class Span:
    """A run of chunk positions within a unit.

    Attributes:
        unit_id: Unit the run belongs to.
        url: Citation link of the hit that started the run.
        positions: Chunk positions in document order.
    """

    unit_id: str
    url: str
    positions: range


def window(
    chunks: Sequence[UnitChunk], center: int, max_tokens: int, used: set[str]
) -> range:
    """Grow a run of chunks around one chunk, within a token budget.

    Args:
        chunks: All chunks of a unit, in document order.
        center: Position of the chunk to grow around; always included.
        max_tokens: Token budget for the run.
        used: Chunk ids already in another passage.

    Returns:
        Positions of the run.
    """
    start = end = center
    total = chunks[center].token_count
    grew = True
    while grew:
        grew = False
        # Following text first: explanations usually continue after the match.
        for position in (end + 1, start - 1):
            if not 0 <= position < len(chunks):
                continue
            chunk = chunks[position]
            if chunk.chunk_id in used or total + chunk.token_count > max_tokens:
                continue
            start, end = min(start, position), max(end, position)
            total += chunk.token_count
            grew = True
    return range(start, end + 1)


def merge_spans(spans: Sequence[Span]) -> list[Span]:
    """Join spans of the same unit that touch.

    Args:
        spans: Non-overlapping spans, best first.

    Returns:
        Merged spans, each keeping the rank and URL of its best part.
    """
    merged: list[Span] = []
    for span in spans:
        touching = [
            index
            for index, other in enumerate(merged)
            if other.unit_id == span.unit_id
            and other.positions.start <= span.positions.stop
            and span.positions.start <= other.positions.stop
        ]
        if not touching:
            merged.append(span)
            continue
        parts = [merged[index] for index in touching] + [span]
        positions = range(
            min(part.positions.start for part in parts),
            max(part.positions.stop for part in parts),
        )
        merged[touching[0]] = Span(parts[0].unit_id, parts[0].url, positions)
        for index in reversed(touching[1:]):
            del merged[index]
    return merged


def expand(
    connection: psycopg.Connection,
    hits: Sequence[RetrievedChunk],
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> list[Passage]:
    """Turn ranked chunks into non-overlapping passages.

    A unit that fits the budget is returned whole. Otherwise neighbors are
    added around the hit. A hit already covered by a better hit's passage is
    skipped. Touching passages of one unit are merged, so a merged passage
    can exceed the budget.

    Args:
        connection: Open database connection.
        hits: Retrieved chunks, best first.
        max_tokens: Token budget per hit's window; a larger single chunk is kept.

    Returns:
        Passages, in the order of their best hits.

    Raises:
        psycopg.Error: If the query fails.
        KeyError: If a hit's unit is no longer in the table.
        StopIteration: If a hit's chunk is no longer in its unit.
    """
    if not hits:
        return []
    params = {"units": sorted({hit.unit_id for hit in hits})}
    units: dict[str, list[UnitChunk]] = {}
    for unit_id, *fields in connection.execute(UNIT_CHUNKS, params).fetchall():
        units.setdefault(unit_id, []).append(UnitChunk(*fields))
    used: set[str] = set()
    spans = []
    for hit in hits:
        if hit.chunk_id in used:
            continue
        chunks = units[hit.unit_id]
        center = next(
            position
            for position, chunk in enumerate(chunks)
            if chunk.chunk_id == hit.chunk_id
        )
        positions = window(chunks, center, max_tokens, used)
        used.update(chunks[position].chunk_id for position in positions)
        spans.append(Span(hit.unit_id, hit.url, positions))
    passages = []
    for span in merge_spans(spans):
        selected = [units[span.unit_id][position] for position in span.positions]
        passages.append(
            Passage(
                unit_id=span.unit_id,
                url=span.url,
                chunk_ids=tuple(chunk.chunk_id for chunk in selected),
                text="\n\n".join(chunk.text for chunk in selected),
                token_count=sum(chunk.token_count for chunk in selected),
            )
        )
    return passages

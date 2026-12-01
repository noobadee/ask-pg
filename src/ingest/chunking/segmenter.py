"""Block-level segmentation of the parser's markdown output.

The parser emits one markdown document per unit. Before any chunking
decision is made, the document is cut into *blocks*: the smallest pieces
that must never be split further by a size-based packer (a code fence, a
pipe table, an admonition, a whole variablelist entry, ...).

Conventions handled here (see the parsing-stage summary):

* ``<!-- id:X -->`` markers appear on their own line before headings,
  tables, examples, etc., and inline at the start of list items.
* Code fences may open on a list-item line (``- ```sql``) and their bodies
  may contain blank lines and column-0 text.
* Variablelist entries and one-column function tables are top-level ``- ``
  list items whose continuation paragraphs are indented.

Markers are removed from block text; the first marker that belongs to a
block is copied into ``Block.anchor_id`` so a citation URL can be built as
``url#anchor_id``.
"""

import logging
import re
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

BlockKind = Literal[
    "heading",
    "paragraph",
    "table_caption",
    "list_item",
    "code",
    "table",
    "admonition",
    "blockquote",
]

ATOMIC_KINDS: frozenset[str] = frozenset({"code", "table", "admonition", "blockquote"})

MARKER_RE = re.compile(r"<!--\s*id:(\S+?)\s*-->")
STANDALONE_MARKER_RE = re.compile(r"^\s*<!--\s*id:(\S+?)\s*-->\s*$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
LIST_START_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
FENCE_RE = re.compile(r"^\s*(?:(?:[-*+]|\d+[.)])\s+)?(`{3,}|~{3,})")
ADMONITION_RE = re.compile(r"^>\s*\*\*[A-Z][A-Za-z ]*:\*\*")
TABLE_CAPTION_RE = re.compile(r"^\*\*Table:")


@dataclass(frozen=True, slots=True)
class Block:
    """One indivisible-or-nearly-indivisible piece of a unit's markdown.

    Attributes:
        kind: Structural kind of the block.
        text: Markdown text of the block with id markers removed.
        anchor_id: First id marker attached to the block, if any.
        level: Heading level (1-6) for headings, otherwise None.
    """

    kind: BlockKind
    text: str
    anchor_id: str | None = None
    level: int | None = None

    @property
    def is_atomic(self) -> bool:
        """Return True if a packer must never split this block."""
        return self.kind in ATOMIC_KINDS


def strip_markers(text: str) -> str:
    """Remove ``<!-- id:... -->`` markers from text.

    Lines that contain nothing but a marker are dropped entirely; markers
    that share a line with other text are removed in place.

    Args:
        text: Markdown text, possibly containing id markers.

    Returns:
        The text without markers.

    Example:
        >>> strip_markers("- <!-- id:guc-x -->**`x`**")
        '- **`x`**'
    """
    
    kept: list[str] = []
    for line in text.split("\n"):
        cleaned = MARKER_RE.sub("", line)
        if cleaned != line and not cleaned.strip():
            continue
        kept.append(cleaned)
    return "\n".join(kept)


def parse_blocks(markdown: str) -> list[Block]:
    """Split one unit's markdown into blocks.

    Args:
        markdown: Full markdown of a unit, as stored in ``units.jsonl``.

    Returns:
        Blocks in document order. A standalone marker line is attached to
        the block that follows it; an inline marker on the first line of a
        block takes precedence. Marker-only trailing lines are dropped.
    """

    lines = markdown.splitlines()
    blocks: list[Block] = []
    pending_anchor: str | None = None
    index = 0

    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        standalone = STANDALONE_MARKER_RE.match(line)
        if standalone:
            pending_anchor = standalone.group(1)
            index += 1
            continue
        kind, end = _consume_block(lines, index)
        blocks.append(_build_block(kind, lines[index:end], pending_anchor))
        pending_anchor = None
        index = end

    return blocks


def _build_block(
    kind: BlockKind, raw_lines: list[str], pending_anchor: str | None
) -> Block:
    """Create a Block from raw lines, resolving anchor and heading level."""

    inline = MARKER_RE.search(raw_lines[0])
    anchor_id = inline.group(1) if inline else pending_anchor
    level: int | None = None

    if kind == "heading":
        heading = HEADING_RE.match(raw_lines[0])
        level = len(heading.group(1)) if heading else None
    text = strip_markers("\n".join(raw_lines))

    return Block(kind=kind, text=text, anchor_id=anchor_id, level=level)


def _consume_block(lines: list[str], start: int) -> tuple[BlockKind, int]:
    """Classify the block starting at ``start`` and find where it ends.

    Args:
        lines: All lines of the document.
        start: Index of the first (non-blank) line of the block.

    Returns:
        The block kind and the exclusive end index.
    """

    line = lines[start]

    if LIST_START_RE.match(line):
        return "list_item", _consume_list_item(lines, start)
    if _opening_fence(line) is not None:
        return "code", _find_fence_end(lines, start)
    if HEADING_RE.match(line):
        return "heading", start + 1
    if line.startswith("|"):
        return "table", _consume_prefixed(lines, start, "|")
    if line.startswith(">"):
        kind: BlockKind = "admonition" if ADMONITION_RE.match(line) else "blockquote"
        return kind, _consume_prefixed(lines, start, ">")
    paragraph_kind: BlockKind = (
        "table_caption" if TABLE_CAPTION_RE.match(line) else "paragraph"
    )

    return paragraph_kind, _consume_paragraph(lines, start)


def _opening_fence(line: str) -> str | None:
    """Return the fence string if the line opens a code fence, else None."""

    match = FENCE_RE.match(line)

    return match.group(1) if match else None


def _closes_fence(line: str, fence: str) -> bool:
    """Return True if the line closes a fence opened with ``fence``."""

    stripped = line.strip()

    return (
        bool(stripped) and set(stripped) == {fence[0]} and len(stripped) >= len(fence)
    )


def _find_fence_end(lines: list[str], start: int) -> int:
    """Return the exclusive end index of the fence opened at ``start``.

    An unterminated fence consumes the rest of the document and logs a
    warning, so no content is silently lost.
    """

    fence = _opening_fence(lines[start])

    if fence is None:
        return start + 1

    for index in range(start + 1, len(lines)):
        if _closes_fence(lines[index], fence):
            return index + 1
    logger.warning("Unterminated code fence starting at line %d", start + 1)

    return len(lines)


def _starts_block(line: str) -> bool:
    """Return True if a column-0 line begins a new top-level block."""

    return bool(
        STANDALONE_MARKER_RE.match(line)
        or LIST_START_RE.match(line)
        or _opening_fence(line) is not None
        or HEADING_RE.match(line)
        or line.startswith(("|", ">"))
    )


def _consume_prefixed(lines: list[str], start: int, prefix: str) -> int:
    """Consume consecutive lines that begin with ``prefix``."""

    index = start

    while index < len(lines) and lines[index].startswith(prefix):
        index += 1

    return index


def _consume_paragraph(lines: list[str], start: int) -> int:
    """Consume lines up to a blank line or the start of another block."""

    index = start + 1

    while (
        index < len(lines) and lines[index].strip() and not _starts_block(lines[index])
    ):
        index += 1

    return index


def _consume_list_item(lines: list[str], start: int) -> int:
    """Consume one top-level list item including its continuation.

    The item continues over blank lines and indented lines, and over any
    code fence regardless of indentation. It ends at a column-0 line that
    follows a blank line or that starts another block. A column-0 line
    directly after text is treated as a lazy continuation.
    """

    index = start

    while index < len(lines):
        line = lines[index]
        if index > start and line.strip() and line[0] not in " \t":
            previous_blank = not lines[index - 1].strip()
            if previous_blank or _starts_block(line):
                break
        if _opening_fence(line) is not None:
            index = _find_fence_end(lines, index)
            continue
        index += 1
    end = index

    while end > start + 1 and not lines[end - 1].strip():
        end -= 1

    return end

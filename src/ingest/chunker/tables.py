"""Splitting of oversized pipe tables into self-contained parts.

Tables are normally atomic. A few reference tables (SQL key words, SQLSTATE
codes, standard feature lists) are far larger than the embedding window is
useful for, so a table that alone exceeds a size limit is cut into row
groups. Each part is a valid standalone table: it carries the caption and
the header rows of the original.
"""

import math
import re

from ingest.chunker.segmenter import Block
from ingest.chunker.tokens import TokenCounter

SEPARATOR_RE = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+\s*$")


def split_oversized_tables(
    blocks: list[Block], counter: TokenCounter, split_above: int, part_target: int
) -> list[Block]:
    """Replace each oversized table (and its caption) by table parts.

    Args:
        blocks: Blocks in document order, as returned by ``parse_blocks``.
        counter: Token counter.
        split_above: Tables with more tokens than this are split.
        part_target: Approximate token budget of each part, including the
            repeated caption and header.

    Returns:
        New block list. Blocks that are not oversized tables, and tables
        that cannot be split (fewer than two data rows), are unchanged.
    """

    result: list[Block] = []
    index = 0

    while index < len(blocks):
        block = blocks[index]
        has_caption = (
            block.kind == "table_caption"
            and index + 1 < len(blocks)
            and blocks[index + 1].kind == "table"
        )

        if not has_caption and block.kind != "table":
            result.append(block)
            index += 1
            continue

        caption = block if has_caption else None
        table = blocks[index + 1] if has_caption else block
        consumed = 2 if has_caption else 1
        parts = _split_table(table, caption, counter, split_above, part_target)
        result.extend(parts if parts is not None else blocks[index : index + consumed])
        index += consumed

    return result


def _split_table(
    table: Block,
    caption: Block | None,
    counter: TokenCounter,
    split_above: int,
    part_target: int,
) -> list[Block] | None:
    """Split one table into balanced parts, or return None to keep it whole."""

    if counter.count(table.text) <= split_above:
        return None

    lines = table.text.split("\n")
    header = lines[:2] if len(lines) >= 2 and SEPARATOR_RE.match(lines[1]) else []
    rows = lines[len(header) :]

    if len(rows) < 2:
        return None

    prefix = [caption.text, ""] if caption is not None else []
    overhead = counter.count("\n".join([*prefix, *header]))
    row_tokens = [counter.count(row) for row in rows]
    groups = _balanced_groups(rows, row_tokens, max(part_target - overhead, 1))

    if len(groups) < 2:
        return None

    anchor_id = (caption.anchor_id if caption is not None else None) or table.anchor_id

    return [
        Block(
            kind="table",
            text="\n".join([*prefix, *header, *group]),
            anchor_id=anchor_id,
        )
        for group in groups
    ]


def _balanced_groups(
    rows: list[str], row_tokens: list[int], budget: int
) -> list[list[str]]:
    """Group consecutive rows into at least two parts of similar token size.

    Each row is assigned to a part by the midpoint of its token span, which
    keeps parts balanced and avoids a tiny trailing part.

    Args:
        rows: Table data rows.
        row_tokens: Token count of each row.
        budget: Desired tokens per part (rows only).

    Returns:
        Non-empty row groups in order.
    """

    total = sum(row_tokens)

    if total <= 0:
        return [rows]

    part_count = min(len(rows), max(2, math.ceil(total / budget)))
    groups: list[list[str]] = [[] for _ in range(part_count)]
    consumed = 0

    for row, tokens in zip(rows, row_tokens, strict=True):
        slot = min(part_count - 1, int((consumed + tokens / 2) * part_count / total))
        groups[slot].append(row)
        consumed += tokens

    return [group for group in groups if group]

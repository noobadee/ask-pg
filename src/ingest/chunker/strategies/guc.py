"""Chunking strategy for configuration-parameter (GUC) pages.

On pages such as ``runtime-config-resource`` every parameter is a top-level
list item whose inline marker id starts with ``guc-``. Each such entry
becomes exactly one chunk with its parameter name in ``guc_name``, so an
exact query like ``work_mem`` lands on one focused chunk.

Everything else on the page (intro prose, tables, admonitions) is packed
with the default size-based strategy. Headings are not repeated inside
entry chunks; instead the heading trail below the page title is recorded in
``ChunkSpec.section`` and added to the embedded text.
"""

import re

from ingest.chunker.models import ChunkSpec
from ingest.chunker.packer import PackerConfig, inherit_anchors, pack_blocks
from ingest.chunker.sections import Trail, label_groups, section_label, update_trail
from ingest.chunker.segmenter import Block
from ingest.chunker.tokens import TokenCounter

GUC_ANCHOR_PREFIX = "guc-"
GUC_NAME_RE = re.compile(r"^[-*+]\s+\*\*`([^`]+)`")


def is_guc_entry(block: Block) -> bool:
    """Return True if the block is a GUC entry (own marker ``guc-*``).

    Must be called on blocks whose anchors have not been inherited yet.

    Args:
        block: A block from ``prepare_blocks``.

    Returns:
        True for a list item carrying its own ``guc-`` anchor.
    """

    return (
        block.kind == "list_item"
        and block.anchor_id is not None
        and block.anchor_id.startswith(GUC_ANCHOR_PREFIX)
    )


def is_guc_unit(blocks: list[Block]) -> bool:
    """Return True if any block of the unit is a GUC entry."""

    return any(is_guc_entry(block) for block in blocks)


def guc_name(block: Block) -> str:
    """Return the parameter name of a GUC entry.

    The name is the first backticked token of the entry's first line. If
    the line has no such token, it is derived from the anchor
    (``guc-work-mem`` gives ``work_mem``).

    Args:
        block: A GUC entry block.

    Returns:
        The parameter name.
    """

    match = GUC_NAME_RE.match(block.text.split("\n", 1)[0])

    if match:
        return match.group(1)

    return (block.anchor_id or "").removeprefix(GUC_ANCHOR_PREFIX).replace("-", "_")


def guc_specs(
    blocks: list[Block], counter: TokenCounter, config: PackerConfig
) -> list[ChunkSpec]:
    """Plan chunks for a unit that contains GUC entries.

    Each entry is one spec (kept whole, even if large). Runs of other
    blocks between entries are packed by the default strategy. Headings
    that sit directly before an entry, or at the end of the unit, are not
    emitted as chunk text; they feed the ``section`` of following entries.
    No other content is dropped.

    Args:
        blocks: Blocks from ``prepare_blocks`` (anchors not yet inherited).
        counter: Token counter.
        config: Size limits.

    Returns:
        Specs in document order.
    """

    entry_flags = [is_guc_entry(block) for block in blocks]
    specs: list[ChunkSpec] = []
    run: list[Block] = []
    trail: Trail = []
    run_trail: Trail = []

    for block, is_entry in zip(inherit_anchors(blocks), entry_flags, strict=True):
        if is_entry:
            specs.extend(_pack_run(run, run_trail, counter, config))
            run = []
            specs.append(
                ChunkSpec(
                    (block,), guc_name=guc_name(block), section=section_label(trail)
                )
            )
            continue

        if not run:
            run_trail = trail

        if block.kind == "heading":
            trail = update_trail(trail, block)

        run.append(block)

    specs.extend(_pack_run(run, run_trail, counter, config))

    return specs


def _pack_run(
    run: list[Block], run_trail: Trail, counter: TokenCounter, config: PackerConfig
) -> list[ChunkSpec]:
    """Pack a run of non-entry blocks, dropping its trailing headings.

    Args:
        run: Consecutive non-entry blocks.
        run_trail: Heading trail in force before the run's first block.
        counter: Token counter.
        config: Size limits.

    Returns:
        Specs for the run, each labelled with its section.
    """

    end = len(run)

    while end > 0 and run[end - 1].kind == "heading":
        end -= 1

    if end == 0:
        return []

    groups = pack_blocks(run[:end], counter, config)
    labels = label_groups(groups, run_trail)

    return [
        ChunkSpec(tuple(group), section=label)
        for group, label in zip(groups, labels, strict=True)
    ]

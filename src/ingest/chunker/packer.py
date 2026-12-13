"""Size-based packing of blocks into chunks.

This is the default strategy and the fallback for every per-``doc_type``
strategy. It groups consecutive blocks, never cuts inside a block, and
prefers to start a new chunk at a heading once the current one is big
enough.
"""

import hashlib
from dataclasses import dataclass, replace

from ingest.chunker.models import Chunk, ChunkSpec, Unit, citation_url
from ingest.chunker.sections import label_groups
from ingest.chunker.segmenter import Block, parse_blocks
from ingest.chunker.tables import split_oversized_tables
from ingest.chunker.tokens import TokenCounter

KEEP_WITH_NEXT_KINDS: frozenset[str] = frozenset({"heading", "table_caption"})

_SizedBlock = tuple[Block, int]


@dataclass(frozen=True, slots=True)
class PackerConfig:
    """Size limits, in tokens.

    Attributes:
        target_min: A chunk below this keeps absorbing blocks.
        target_max: Above this (and past ``target_min``) a new chunk starts.
        soft_max: A chunk is never grown past this by adding a block.
            A single block may still exceed it (indivisible content).
        oversize_flag: Chunks above this are flagged for review.
    """

    target_min: int = 300
    target_max: int = 800
    soft_max: int = 1500
    oversize_flag: int = 4000

    def __post_init__(self) -> None:
        """Validate that the limits are ordered.

        Raises:
            ValueError: If the limits are not 0 < min <= max <= soft <= flag.
        """

        if (
            not 0
            < self.target_min
            <= self.target_max
            <= self.soft_max
            <= self.oversize_flag
        ):
            raise ValueError(
                "limits must satisfy 0 < target_min <= target_max <= soft_max <= oversize_flag"
            )


def inherit_anchors(blocks: list[Block]) -> list[Block]:
    """Give every block the nearest preceding anchor when it has none.

    Args:
        blocks: Blocks in document order.

    Returns:
        New blocks where ``anchor_id`` is never None after the first anchor
        has been seen.
    """

    result: list[Block] = []
    current: str | None = None

    for block in blocks:
        if block.anchor_id is not None:
            current = block.anchor_id
            result.append(block)
        else:
            result.append(replace(block, anchor_id=current))

    return result


def pack_blocks(
    blocks: list[Block], counter: TokenCounter, config: PackerConfig
) -> list[list[Block]]:
    """Group consecutive blocks into chunk-sized groups.

    Rules, in order of precedence:

    1. Adding a block never pushes a non-empty group past ``soft_max``.
    2. Once a group has ``target_min`` tokens, a heading or a block that
       would pass ``target_max`` starts a new group.
    3. A heading or table caption is never left at the end of a group; it
       moves to the next group.
    4. A last group below ``target_min`` is merged into the previous one if
       the result fits in ``soft_max``.

    Args:
        blocks: Blocks in document order.
        counter: Token counter.
        config: Size limits.

    Returns:
        Groups of blocks, in order, covering every input block exactly once.
    """

    groups: list[list[_SizedBlock]] = []
    current: list[_SizedBlock] = []

    current_tokens = 0
    for block in blocks:
        tokens = counter.count(block.text)

        if current and _should_flush(current_tokens, tokens, block, config):
            kept, carried = _split_trailing_keep_with_next(current)

            if kept:
                groups.append(kept)
                current = carried
                current_tokens = sum(size for _, size in current)

        current.append((block, tokens))
        current_tokens += tokens

    if current:
        groups.append(current)

    return [
        [block for block, _ in group] for group in _merge_small_tail(groups, config)
    ]


def _should_flush(
    current_tokens: int, tokens: int, block: Block, config: PackerConfig
) -> bool:
    """Decide whether ``block`` should start a new group."""

    if current_tokens + tokens > config.soft_max:
        return True

    if current_tokens < config.target_min:
        return False

    return block.kind == "heading" or current_tokens + tokens > config.target_max


def _split_trailing_keep_with_next(
    group: list[_SizedBlock],
) -> tuple[list[_SizedBlock], list[_SizedBlock]]:
    """Split off trailing headings and captions that must stay with what follows."""

    cut = len(group)

    while cut > 0 and group[cut - 1][0].kind in KEEP_WITH_NEXT_KINDS:
        cut -= 1

    return group[:cut], group[cut:]


def _merge_small_tail(
    groups: list[list[_SizedBlock]], config: PackerConfig
) -> list[list[_SizedBlock]]:
    """Merge an undersized last group into its predecessor when it fits."""

    if len(groups) < 2:
        return groups

    last_tokens = sum(size for _, size in groups[-1])
    previous_tokens = sum(size for _, size in groups[-2])

    if (
        last_tokens < config.target_min
        and previous_tokens + last_tokens <= config.soft_max
    ):
        return [*groups[:-2], groups[-2] + groups[-1]]

    return groups


def build_chunks(
    unit: Unit, specs: list[ChunkSpec], counter: TokenCounter, config: PackerConfig
) -> list[Chunk]:
    """Turn chunk specs into Chunk records with metadata.

    The embedded text is the breadcrumb (plus the spec's section, if any)
    followed by the body.

    Args:
        unit: Source unit.
        specs: Planned chunks, in document order.
        counter: Token counter, applied to the final embedded text.
        config: Size limits (for the oversize flag).

    Returns:
        One Chunk per spec that has blocks, in order.
    """

    chunks: list[Chunk] = []

    for spec in (s for s in specs if s.blocks):
        body = "\n\n".join(block.text for block in spec.blocks)
        head = " > ".join(part for part in (unit.breadcrumb, spec.section) if part)
        embed_text = f"{head}\n\n{body}" if head else body
        anchor_id = spec.blocks[0].anchor_id or unit.id
        token_count = counter.count(embed_text)
        chunks.append(
            Chunk(
                chunk_id=f"{unit.id}:{len(chunks):03d}",
                unit_id=unit.id,
                parent_id=unit.parent_id,
                anchor_id=anchor_id,
                url=citation_url(unit.url, anchor_id, unit.id),
                doc_type=unit.doc_type,
                breadcrumb=unit.breadcrumb,
                text=body,
                embed_text=embed_text,
                content_hash=hashlib.sha256(embed_text.encode("utf-8")).hexdigest(),
                token_count=token_count,
                oversized=token_count > config.oversize_flag,
                command_names=unit.command_names,
                guc_name=spec.guc_name,
            )
        )

    return chunks


def prepare_blocks(
    markdown: str, counter: TokenCounter, config: PackerConfig
) -> list[Block]:
    """Segment a unit's markdown and split oversized tables.

    Anchors are not inherited yet, so strategies can still tell which
    blocks carry their own marker.

    Args:
        markdown: Unit markdown.
        counter: Token counter.
        config: Size limits.

    Returns:
        Blocks ready for a chunking strategy.
    """

    return split_oversized_tables(
        parse_blocks(markdown), counter, config.soft_max, config.target_max
    )


def default_specs(
    blocks: list[Block], counter: TokenCounter, config: PackerConfig
) -> list[ChunkSpec]:
    """Plan chunks with the default size-based strategy.

    Args:
        blocks: Blocks from ``prepare_blocks``.
        counter: Token counter.
        config: Size limits.

    Returns:
        One spec per packed group, each labelled with the heading trail in
        force where the group starts.
    """

    groups = pack_blocks(inherit_anchors(blocks), counter, config)
    labels = label_groups(groups)

    return [
        ChunkSpec(tuple(group), section=label)
        for group, label in zip(groups, labels, strict=True)
    ]


def chunk_unit(unit: Unit, counter: TokenCounter, config: PackerConfig) -> list[Chunk]:
    """Chunk one unit with the default size-based strategy.

    Tables larger than ``config.soft_max`` are first split into
    self-contained parts of about ``config.target_max`` tokens.

    Args:
        unit: Unit to chunk.
        counter: Token counter.
        config: Size limits.

    Returns:
        The unit's chunks.
    """

    blocks = prepare_blocks(unit.markdown, counter, config)

    return build_chunks(unit, default_specs(blocks, counter, config), counter, config)

"""Size-based packing of blocks into chunks.

This is the default strategy and the fallback for every per-``doc_type``
strategy. It groups consecutive blocks, never cuts inside a block, and
prefers to start a new chunk at a heading once the current one is big
enough.
"""

import hashlib
from dataclasses import dataclass, replace

from ingest.chunker.models import Chunk, Unit, citation_url
from ingest.chunker.segmenter import Block, parse_blocks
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
) -> list[list[Block]]: ...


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

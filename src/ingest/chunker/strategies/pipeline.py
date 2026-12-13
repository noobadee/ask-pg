"""Strategy selection: chunk a unit with the strategy that fits it."""

from ingest.chunker.models import Chunk, Unit
from ingest.chunker.packer import (
    PackerConfig,
    build_chunks,
    default_specs,
    prepare_blocks,
)
from ingest.chunker.strategies.guc import guc_specs, is_guc_unit
from ingest.chunker.tokens import TokenCounter


def chunk_unit_with_strategy(
    unit: Unit, counter: TokenCounter, config: PackerConfig
) -> list[Chunk]:
    """Chunk a unit with the most specific strategy that applies.

    Units containing GUC entries use the GUC strategy; everything else uses
    the default size-based strategy.

    Args:
        unit: Unit to chunk.
        counter: Token counter.
        config: Size limits.

    Returns:
        The unit's chunks.
    """

    blocks = prepare_blocks(unit.markdown, counter, config)

    if is_guc_unit(blocks):
        specs = guc_specs(blocks, counter, config)
    else:
        specs = default_specs(blocks, counter, config)

    return build_chunks(unit, specs, counter, config)

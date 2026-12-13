"""Command line interface: chunk ``units.jsonl`` into ``chunks.jsonl``.

Examples:
    python -m chunker out/units.jsonl --out out/chunks.jsonl
    python -m chunker out/units.jsonl --unit sql-vacuum --show --counter whitespace
"""

import argparse
import json
import logging
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path

from ingest.chunker.models import Chunk, Unit
from ingest.chunker.packer import PackerConfig
from ingest.chunker.pipeline import chunk_unit_with_strategy
from ingest.chunker.tokens import QwenTokenCounter, TokenCounter, WhitespaceTokenCounter
from ingest.chunker.units_io import load_units, select_units

logger = logging.getLogger(__name__)

SIZE_BINS: tuple[tuple[str, int], ...] = (
    ("<=100", 100),
    ("<=300", 300),
    ("<=800", 800),
    ("<=1500", 1500),
    ("<=4000", 4000),
)


def make_counter(name: str) -> TokenCounter:
    """Create a token counter by name.

    Args:
        name: ``qwen`` (real tokenizer, needs the model files) or
            ``whitespace`` (fast approximation for development).

    Returns:
        The counter.

    Raises:
        ValueError: If the name is unknown.
        ImportError: If ``qwen`` is requested without ``tokenizers``.
    """

    if name == "qwen":
        return QwenTokenCounter.from_pretrained()

    if name == "whitespace":
        return WhitespaceTokenCounter()

    raise ValueError(f"unknown counter {name!r}")


def chunk_units(
    units: Iterable[Unit], counter: TokenCounter, config: PackerConfig
) -> list[Chunk]:
    """Chunk every unit with the strategy that fits it.

    Args:
        units: Units to chunk.
        counter: Token counter.
        config: Size limits.

    Returns:
        All chunks, unit by unit, in input order.
    """

    return [
        c for unit in units for c in chunk_unit_with_strategy(unit, counter, config)
    ]


def write_chunks(chunks: Iterable[Chunk], path: Path) -> int:
    """Write chunks as JSON Lines.

    Args:
        chunks: Chunks to write.
        path: Output file; parent directories are created.

    Returns:
        The number of chunks written.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            count += 1

    return count


def size_histogram(chunks: Iterable[Chunk]) -> dict[str, int]:
    """Count chunks per token-size bin.

    Args:
        chunks: Chunks to count.

    Returns:
        Mapping of bin label to count, in ascending bin order. Empty bins
        are omitted.
    """

    counts: Counter[str] = Counter()

    for chunk in chunks:
        label = next(
            (name for name, limit in SIZE_BINS if chunk.token_count <= limit), ">4000"
        )
        counts[label] += 1

    order = [name for name, _ in SIZE_BINS] + [">4000"]

    return {name: counts[name] for name in order if counts[name]}


def format_summary(chunks: list[Chunk], unit_count: int) -> str:
    """Build a short human-readable summary of a chunking run."""

    guc = sum(1 for c in chunks if c.guc_name)
    largest = sorted(chunks, key=lambda c: -c.token_count)[:5]
    lines = [
        f"{len(chunks)} chunks from {unit_count} units ({guc} GUC chunks)",
        f"size bins: {size_histogram(chunks)}",
        "largest: " + ", ".join(f"{c.chunk_id} ({c.token_count})" for c in largest),
    ]

    return "\n".join(lines)


def format_preview(chunks: Iterable[Chunk]) -> str:
    """Render chunks for eyeballing: a header line and the embedded text."""

    parts = []

    for chunk in chunks:
        header = (
            f"=== {chunk.chunk_id} | {chunk.token_count} tokens | "
            f"url={chunk.url} | guc={chunk.guc_name}"
        )
        parts.append(f"{header}\n{chunk.embed_text}\n")

    return "\n".join(parts)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""

    defaults = PackerConfig()
    parser = argparse.ArgumentParser(prog="chunker", description=__doc__.split("\n")[0])
    parser.add_argument("units", type=Path, help="path to units.jsonl")
    parser.add_argument("--out", type=Path, default=Path("out/chunks.jsonl"))
    parser.add_argument("--counter", choices=["qwen", "whitespace"], default="qwen")
    parser.add_argument(
        "--doc-type", action="append", help="keep only this doc_type (repeatable)"
    )
    parser.add_argument(
        "--unit", action="append", help="keep only this unit id (repeatable)"
    )
    parser.add_argument(
        "--show", action="store_true", help="print chunks instead of writing"
    )
    parser.add_argument("--target-min", type=int, default=defaults.target_min)
    parser.add_argument("--target-max", type=int, default=defaults.target_max)
    parser.add_argument("--soft-max", type=int, default=defaults.soft_max)
    parser.add_argument("--oversize-flag", type=int, default=defaults.oversize_flag)

    return parser


def _as_frozenset(values: list[str] | None) -> frozenset[str] | None:
    """Convert an optional list of CLI values to a frozenset."""

    return frozenset(values) if values else None


def main(argv: Sequence[str] | None = None) -> int:
    """Run the chunker.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on a data or setup error.
    """

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.show and not args.unit:
        parser.error("--show requires at least one --unit")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        config = PackerConfig(
            args.target_min, args.target_max, args.soft_max, args.oversize_flag
        )
        counter = make_counter(args.counter)
        units = list(
            select_units(
                load_units(args.units),
                doc_types=_as_frozenset(args.doc_type),
                unit_ids=_as_frozenset(args.unit),
            )
        )
    except (OSError, ValueError, ImportError) as error:
        logger.error("%s", error)
        return 1

    chunks = chunk_units(units, counter, config)

    if args.show:
        print(format_preview(chunks))
        return 0

    written = write_chunks(chunks, args.out)
    logger.info("wrote %d chunks to %s", written, args.out)

    print(format_summary(chunks, len(units)))

    return 0

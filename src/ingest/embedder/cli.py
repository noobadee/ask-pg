"""Command-line entry point: embed chunks into the cache, resuming where it stopped."""

from __future__ import annotations

import argparse
from pathlib import Path

from ingest.embedder.batching import load_items
from ingest.embedder.runner import embed_pending, select_pending
from ingest.embedder.store import EmbeddingSettings, EmbeddingStore


class ProgressPrinter:
    """Print one progress line each time the completed percentage increases."""

    def __init__(self) -> None:
        """Start with no progress reported."""
        self._last_percent = -1

    def __call__(self, done_tokens: int, total_tokens: int, elapsed: float) -> None:
        """Report progress.

        Args:
            done_tokens: Tokens embedded so far.
            total_tokens: Tokens to embed in this run.
            elapsed: Seconds since the run started.
        """
        percent = 100 * done_tokens // total_tokens if total_tokens else 100
        if percent <= self._last_percent and done_tokens < total_tokens:
            return
        self._last_percent = percent
        rate = done_tokens / elapsed if elapsed > 0 else 0.0
        remaining = (total_tokens - done_tokens) / rate / 60 if rate > 0 else 0.0
        print(
            f"{percent:3d}%  {done_tokens}/{total_tokens} tokens  "
            f"{rate:6.1f} tok/s  elapsed {elapsed / 60:6.1f} min  eta {remaining:6.1f} min",
            flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list, or None to use ``sys.argv``.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(prog="python -m embedder", description=__doc__)
    parser.add_argument("--chunks", type=Path, default=Path("src/out/chunks.jsonl"))
    parser.add_argument("--db", type=Path, default=Path("src/out/embeddings.sqlite"))
    parser.add_argument(
        "--doc-type", action="append", dest="doc_types", help="repeatable"
    )
    parser.add_argument(
        "--exclude-doc-type",
        action="append",
        dest="exclude_doc_types",
        help="repeatable",
    )
    parser.add_argument("--unit", action="append", dest="unit_ids", help="repeatable")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--budget", type=int, default=4096, help="padded tokens per batch"
    )
    return parser.parse_args(argv)


def _as_set(values: list[str] | None) -> frozenset[str] | None:
    """Convert an optional list of CLI values to an optional frozenset."""
    return frozenset(values) if values else None


def main(argv: list[str] | None = None) -> int:
    """Run the embedding command.

    Args:
        argv: Argument list, or None to use ``sys.argv``.

    Returns:
        Process exit code.
    """
    args = parse_args(argv)
    items = load_items(
        args.chunks,
        doc_types=_as_set(args.doc_types),
        exclude_doc_types=_as_set(args.exclude_doc_types),
        unit_ids=_as_set(args.unit_ids),
    )
    if not items:
        print("No chunks match the filters.")
        return 1
    settings = EmbeddingSettings(dtype=args.dtype)
    with EmbeddingStore.open(args.db, settings) as store:
        pending = select_pending(items, store.cached_hashes())
        pending_tokens = sum(item.token_count for item in pending)
        print(
            f"{len(items)} chunks selected, {len(items) - len(pending)} already cached, "
            f"{len(pending)} to embed ({pending_tokens} tokens)"
        )
        if not pending:
            print(f"Nothing to embed. Store holds {store.count()} vectors.")
            return 0
        # Imported here so --help and the pure modules work without loading torch.
        from ingest.embedder.encoder import QwenEncoder

        encoder = QwenEncoder.load(settings, args.threads)
        try:
            stats = embed_pending(
                pending, encoder, store, args.budget, ProgressPrinter()
            )
        except KeyboardInterrupt:
            print(
                f"\nInterrupted. Store holds {store.count()} vectors; rerun to resume."
            )
            return 130
        print(
            f"Embedded {stats.embedded} chunks ({stats.tokens} tokens) in "
            f"{stats.seconds / 60:.1f} min at {stats.tokens_per_second:.1f} tok/s. "
            f"Store holds {store.count()} vectors."
        )
    return 0

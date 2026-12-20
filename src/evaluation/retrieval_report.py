"""Plain-text formatting for retrieval metrics."""

from collections.abc import Mapping, Sequence

from evaluation.retrieval_metrics import CaseScore, Summary


def format_summary_table(rows: Mapping[str, Summary]) -> str:
    """Format summaries as an aligned text table.

    Args:
        rows: Row label to summary. All summaries must share the same cutoffs.

    Returns:
        A table with one row per label: case count, hit rate and recall at
        each cutoff, and MRR.

    Raises:
        ValueError: If rows is empty.
    """
    if not rows:
        raise ValueError("no rows to format")
    ks = next(iter(rows.values())).ks
    header = ["group", "n"]
    header += [f"hit@{k}" for k in ks]
    header += [f"recall@{k}" for k in ks]
    header.append("mrr")

    body: list[list[str]] = []
    for name, summary in rows.items():
        cells = [name, str(summary.count)]
        cells += [f"{value:.2f}" for value in summary.hit_rate]
        cells += [f"{value:.2f}" for value in summary.recall]
        cells.append(f"{summary.mrr:.2f}")
        body.append(cells)

    widths = [max(len(row[i]) for row in [header, *body]) for i in range(len(header))]
    lines = [
        "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        )
        for row in [header, *body]
    ]
    return "\n".join(lines)


def format_misses(
    scores: Sequence[CaseScore],
    gold_by_id: Mapping[str, Sequence[str]],
    shown_pages: int = 5,
) -> str:
    """List the cases where no gold page was returned at all.

    Args:
        scores: Per-case scores.
        gold_by_id: Maps a case id to its gold page URLs.
        shown_pages: How many returned pages to print per miss.

    Returns:
        One block per miss, or a short note if there were none.
    """
    blocks: list[str] = []
    for score in scores:
        if score.first_gold_rank is not None:
            continue
        lines = [f"{score.case_id}: no gold page returned"]
        lines += [f"  gold: {url}" for url in gold_by_id[score.case_id]]
        lines += [f"  got:  {page}" for page in score.ranked_pages[:shown_pages]]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "No complete misses."


def format_late_hits(scores: Sequence[CaseScore]) -> str:
    """List cases whose first gold page was found but not ranked first.

    Args:
        scores: Per-case scores.

    Returns:
        One line per case with its first gold page rank, or a short note if
        every found gold page was ranked first.
    """
    lines = [
        f"{score.case_id}: first gold page at rank {score.first_gold_rank}"
        for score in scores
        if score.first_gold_rank is not None and score.first_gold_rank > 1
    ]
    return "\n".join(lines) if lines else "Every found gold page was ranked first."

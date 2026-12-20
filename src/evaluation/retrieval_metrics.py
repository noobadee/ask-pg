"""Page-level retrieval metrics.

Gold labels in the eval set are documentation page URLs, so retrieval is
scored on the ordered list of pages the system returned. Several passages
from one page count as a single page, ranked where the page first appears.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

DEFAULT_KS: tuple[int, ...] = (1, 3, 5)


def normalize_url(url: str) -> str:
    """Reduce a URL to a comparable page identity.

    Drops the fragment and query, lowercases scheme and host, and removes a
    trailing slash.

    Args:
        url: A documentation URL, possibly with an anchor.

    Returns:
        The normalized URL.
    """
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/")
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}{path}"


def unique_pages(urls: Iterable[str]) -> tuple[str, ...]:
    """Normalize URLs and drop repeats, keeping first-seen order.

    Args:
        urls: Passage URLs in ranked order.

    Returns:
        Distinct normalized page URLs in ranked order.
    """
    seen: set[str] = set()
    pages: list[str] = []
    for url in urls:
        page = normalize_url(url)
        if page not in seen:
            seen.add(page)
            pages.append(page)
    return tuple(pages)


@dataclass(frozen=True)
class CaseScore:
    """Retrieval result for one case.

    The tuples `hits` and `recalls` are aligned with `ks`.

    Attributes:
        case_id: The eval case id.
        ks: The cutoffs the case was scored at.
        hits: Whether at least one gold page is within each cutoff.
        recalls: Fraction of gold pages found within each cutoff.
        reciprocal_rank: 1 / rank of the first gold page, or 0.0 if absent.
        first_gold_rank: 1-based rank of the first gold page, or None.
        ranked_pages: The distinct pages that were returned, in order.
    """

    case_id: str
    ks: tuple[int, ...]
    hits: tuple[bool, ...]
    recalls: tuple[float, ...]
    reciprocal_rank: float
    first_gold_rank: int | None
    ranked_pages: tuple[str, ...]


def score_case(
    case_id: str,
    gold_sources: Sequence[str],
    returned_urls: Iterable[str],
    ks: tuple[int, ...] = DEFAULT_KS,
) -> CaseScore:
    """Score the ranked pages returned for one case.

    Args:
        case_id: The eval case id.
        gold_sources: Gold page URLs. Must not be empty.
        returned_urls: Passage URLs in ranked order. Repeats are merged.
        ks: Cutoffs, each at least 1.

    Returns:
        The per-case score.

    Raises:
        ValueError: If gold_sources is empty, or ks is empty or has a value
            below 1.
    """
    if not gold_sources:
        raise ValueError(f"case {case_id} has no gold sources to score against")
    if not ks or min(ks) < 1:
        raise ValueError("ks must be a non-empty tuple of integers >= 1")

    gold = {normalize_url(url) for url in gold_sources}
    pages = unique_pages(returned_urls)

    first_gold_rank = next(
        (rank for rank, page in enumerate(pages, start=1) if page in gold), None
    )
    hits = tuple(first_gold_rank is not None and first_gold_rank <= k for k in ks)
    recalls = tuple(len(gold.intersection(pages[:k])) / len(gold) for k in ks)
    reciprocal_rank = 0.0 if first_gold_rank is None else 1.0 / first_gold_rank
    return CaseScore(
        case_id=case_id,
        ks=ks,
        hits=hits,
        recalls=recalls,
        reciprocal_rank=reciprocal_rank,
        first_gold_rank=first_gold_rank,
        ranked_pages=pages,
    )


@dataclass(frozen=True)
class Summary:
    """Aggregate retrieval metrics over a set of cases.

    Attributes:
        count: Number of cases.
        ks: The cutoffs, aligned with `hit_rate` and `recall`.
        hit_rate: Share of cases with a gold page within each cutoff.
        recall: Mean fraction of gold pages found within each cutoff.
        mrr: Mean reciprocal rank.
    """

    count: int
    ks: tuple[int, ...]
    hit_rate: tuple[float, ...]
    recall: tuple[float, ...]
    mrr: float


def summarize(scores: Sequence[CaseScore]) -> Summary:
    """Average per-case scores.

    Args:
        scores: Scores computed with the same cutoffs.

    Returns:
        The aggregate summary.

    Raises:
        ValueError: If scores is empty or the cutoffs differ between cases.
    """
    if not scores:
        raise ValueError("cannot summarize an empty list of scores")
    ks = scores[0].ks
    if any(score.ks != ks for score in scores):
        raise ValueError("all scores must use the same cutoffs")

    count = len(scores)
    hit_rate = tuple(
        sum(score.hits[i] for score in scores) / count for i in range(len(ks))
    )
    recall = tuple(
        sum(score.recalls[i] for score in scores) / count for i in range(len(ks))
    )
    mrr = sum(score.reciprocal_rank for score in scores) / count
    return Summary(count=count, ks=ks, hit_rate=hit_rate, recall=recall, mrr=mrr)


def summarize_by(
    scores: Sequence[CaseScore], labels: Mapping[str, str]
) -> dict[str, Summary]:
    """Summarize scores per group.

    Args:
        scores: Per-case scores.
        labels: Maps a case id to its group name, such as its bucket.

    Returns:
        One summary per group, ordered by group name.

    Raises:
        KeyError: If a scored case id has no label.
    """
    groups: dict[str, list[CaseScore]] = {}
    for score in scores:
        groups.setdefault(labels[score.case_id], []).append(score)
    return {name: summarize(groups[name]) for name in sorted(groups)}

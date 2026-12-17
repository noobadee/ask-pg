"""Retrieve chunks from the ``chunks`` table by vector or hybrid ranking."""

import re
from dataclasses import dataclass

import psycopg

DEFAULT_EXCLUDED = ("release_notes", "bibliography")

# With an empty keyword query the keyword list is empty, leaving vector order.
# Keyword terms are ORed: requiring all of them would fail on full questions.
RETRIEVE = """
WITH query AS (
    SELECT replace(plainto_tsquery('english', %(text)s)::text, '&', '|')::tsquery
        || replace(plainto_tsquery('simple', %(identifiers)s)::text, '&', '|')::tsquery AS terms
),
by_vector AS (
    SELECT content_hash,
           row_number() OVER (ORDER BY embedding <=> %(vector)s::vector, chunk_id) AS position
    FROM chunks
    WHERE doc_type <> ALL(%(excluded)s::text[])
    ORDER BY position
    LIMIT %(candidates)s
),
by_keyword AS (
    SELECT content_hash,
           row_number() OVER (ORDER BY ts_rank_cd(search, terms, 1) DESC, chunk_id) AS position
    FROM chunks, query
    WHERE search @@ terms AND doc_type <> ALL(%(excluded)s::text[])
    ORDER BY position
    LIMIT %(candidates)s
),
fused AS (
    SELECT content_hash,
           v.position AS vector_rank,
           k.position AS keyword_rank,
           coalesce(1.0 / (%(rrf_k)s + v.position), 0)
             + coalesce(1.0 / (%(rrf_k)s + k.position), 0) AS score
    FROM by_vector v FULL JOIN by_keyword k USING (content_hash)
)
SELECT chunk_id, unit_id, parent_id, chunk_index, doc_type, url, text,
       score::float8, vector_rank, keyword_rank
FROM fused JOIN chunks USING (content_hash)
ORDER BY score DESC, vector_rank NULLS LAST, chunk_id
LIMIT %(top_k)s
"""


@dataclass(frozen=True)
class RetrieverConfig:
    """Settings for one retrieval.

    Attributes:
        top_k: Number of results.
        use_keywords: Fuse keyword ranking with vector ranking.
        excluded: Document types to leave out.
        candidates: Length of each ranked list before fusion.
        rrf_k: Reciprocal rank fusion constant.
    """

    top_k: int = 5
    use_keywords: bool = False
    excluded: tuple[str, ...] = DEFAULT_EXCLUDED
    candidates: int = 50
    rrf_k: int = 60

    def __post_init__(self) -> None:
        """Validate the limits.

        Raises:
            ValueError: If top_k is not between 1 and candidates, or rrf_k is negative.
        """
        if not 1 <= self.top_k <= self.candidates:
            raise ValueError(f"top_k must be between 1 and {self.candidates}")
        if self.rrf_k < 0:
            raise ValueError("rrf_k must not be negative")


@dataclass(frozen=True)
class RetrievedChunk:
    """One retrieved chunk.

    Attributes:
        chunk_id: Chunk identifier.
        unit_id: Identifier of the unit the chunk belongs to.
        parent_id: Identifier of the parent unit, or None.
        chunk_index: Position of the chunk within its unit.
        doc_type: Document type.
        url: Citation link.
        text: Clean body for the LLM.
        score: Reciprocal rank fusion score, not a similarity.
        vector_rank: Position in the vector list, or None.
        keyword_rank: Position in the keyword list, or None.
    """

    chunk_id: str
    unit_id: str
    parent_id: str | None
    chunk_index: int
    doc_type: str
    url: str
    text: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None


def identifiers(query: str) -> str:
    """Pick out words that stemming would damage, such as ``work_mem`` or ``--no-owner``.

    Args:
        query: Question string.

    Returns:
        The words containing an underscore or starting with a dash, space separated.
    """
    return " ".join(re.findall(r"(?<!\S)(?:--?\w[\w-]*|\w*_[\w.]*\w)", query))


def retrieve(
    connection: psycopg.Connection,
    vector: str,
    query: str,
    config: RetrieverConfig | None = None,
) -> list[RetrievedChunk]:
    """Return the best chunks for a question.

    Args:
        connection: Open database connection.
        vector: Query embedding as a pgvector text literal.
        query: Question, used only when keyword ranking is on.
        config: Retrieval settings; defaults to vector ranking, top 5.

    Returns:
        Chunks, best first.

    Raises:
        psycopg.Error: If the query fails.
    """
    config = config or RetrieverConfig()
    keyword_query = query if config.use_keywords else ""
    params = {
        "vector": vector,
        "text": keyword_query,
        "identifiers": identifiers(keyword_query),
        "excluded": list(config.excluded),
        "candidates": config.candidates,
        "rrf_k": config.rrf_k,
        "top_k": config.top_k,
    }
    rows = connection.execute(RETRIEVE, params).fetchall()
    return [RetrievedChunk(*row) for row in rows]

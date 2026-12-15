"""Query formatting for Qwen3-Embedding, which expects an instruction prefix on queries."""

from __future__ import annotations

DEFAULT_TASK = (
    "Given a question about PostgreSQL, retrieve relevant documentation passages "
    "that answer the question"
)


def format_query(query: str, task: str = DEFAULT_TASK) -> str:
    """Wrap a query in the instruction format from the Qwen3-Embedding model card.

    Documents are embedded without any prefix; only queries get this one. The format has
    no space after ``Query:``.

    Args:
        query: The user's question or search text.
        task: One-sentence task description, preferably in English.

    Returns:
        The string to embed for this query.

    Raises:
        ValueError: If ``query`` is empty or only whitespace.
    """
    stripped = query.strip()
    if not stripped:
        raise ValueError("query must not be empty")
    return f"Instruct: {task}\nQuery:{stripped}"

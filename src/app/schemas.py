"""Request and response bodies."""

from pydantic import BaseModel, ConfigDict, Field


class RetrieveRequest(BaseModel):
    """A retrieval request.

    Attributes:
        query: Question to search for.
        top_k: Number of chunks to retrieve before expansion.
        use_keywords: Fuse keyword ranking with vector ranking.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    use_keywords: bool = False


class PassageOut(BaseModel):
    """One passage for the LLM.

    Attributes:
        unit_id: Unit the passage comes from.
        url: Citation link.
        chunk_ids: Chunks included, in document order.
        text: Passage body.
        token_count: Size in tokens.
    """

    model_config = ConfigDict(from_attributes=True)

    unit_id: str
    url: str
    chunk_ids: tuple[str, ...]
    text: str
    token_count: int


class RetrieveResponse(BaseModel):
    """The passages for one question.

    Attributes:
        passages: Passages, best first.
    """

    passages: list[PassageOut]

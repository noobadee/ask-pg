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


class AskRequest(RetrieveRequest):
    """A question to answer from the documentation.

    Takes the same fields as RetrieveRequest: query, top_k and use_keywords.
    """


class SourceOut(BaseModel):
    """A documentation page cited in an answer.

    Attributes:
        number: Citation number as it appears in the answer text.
        url: Link to the documentation page.
    """

    model_config = ConfigDict(from_attributes=True)

    number: int
    url: str


class AskResponse(BaseModel):
    """A generated answer.

    Attributes:
        answer: Answer text with [N] citation markers.
        answered: False when the passages did not answer the question.
        sources: Sources cited in the text, in order of first citation.
    """

    answer: str
    answered: bool
    sources: list[SourceOut]


class TurnOut(AskResponse):
    """One saved question and its answer.

    Attributes:
        question: The user's question.
    """

    question: str


class SessionResponse(BaseModel):
    """The signed-in user's current conversation.

    Attributes:
        turns: Completed turns, oldest first.
        max_turns: Number of questions a session allows.
    """

    turns: list[TurnOut]
    max_turns: int

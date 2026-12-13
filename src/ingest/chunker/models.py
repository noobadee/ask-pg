"""Data containers shared by the chunking stages."""

from collections.abc import Mapping
from dataclasses import dataclass

from ingest.chunker.segmenter import Block


@dataclass(frozen=True, slots=True)
class Unit:
    """One parsed documentation unit (a record of ``units.jsonl``).

    Attributes:
        id: Unit id, also the page anchor-free id (e.g. ``sql-vacuum``).
        url: Canonical page URL without fragment.
        doc_type: Parser classification (e.g. ``admin``, ``sql_command``).
        breadcrumb: Human-readable path such as ``Part > Chapter > Section``.
        parent_id: Id of the parent unit, if any.
        markdown: Full markdown of the unit, including id markers.
        title: Unit title.
        command_names: Command names for refentries, empty otherwise.
    """

    id: str
    url: str
    doc_type: str
    breadcrumb: str
    parent_id: str | None
    markdown: str
    title: str = ""
    command_names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    """A planned chunk: the blocks it contains plus strategy metadata.

    Attributes:
        blocks: Blocks that make up the chunk body, in document order.
        guc_name: Configuration parameter name, for GUC entry chunks.
        section: Heading trail below the unit title (for example
            ``Memory``), added to the breadcrumb of the embedded text.
    """

    blocks: tuple[Block, ...]
    guc_name: str | None = None
    section: str = ""


@dataclass(frozen=True, slots=True)
class Chunk:
    """One retrievable chunk.

    Attributes:
        chunk_id: Stable id, ``<unit_id>:<index>``.
        unit_id: Id of the source unit.
        parent_id: Parent unit id, for small-to-big expansion.
        anchor_id: Nearest preceding marker id, or the unit id.
        url: Citation URL (page URL plus fragment when the anchor differs).
        doc_type: Parser classification of the source unit.
        breadcrumb: Breadcrumb of the source unit.
        text: Chunk body, markers removed, no breadcrumb. Shown to the LLM.
        embed_text: Breadcrumb followed by the body. This is what is embedded.
        content_hash: SHA-256 of ``embed_text``, the embedding cache key.
        token_count: Token count of ``embed_text``.
        oversized: True if ``token_count`` exceeds the review threshold.
        command_names: Command names carried over from the unit.
        guc_name: Configuration parameter name for GUC chunks.
    """

    chunk_id: str
    unit_id: str
    parent_id: str | None
    anchor_id: str
    url: str
    doc_type: str
    breadcrumb: str
    text: str
    embed_text: str
    content_hash: str
    token_count: int
    oversized: bool
    command_names: tuple[str, ...] = ()
    guc_name: str | None = None


def citation_url(page_url: str, anchor_id: str, unit_id: str) -> str:
    """Build the citation URL for an anchor.

    The unit's own anchor maps to the bare page URL. GUC anchors may need
    upper-casing on the official site (unverified); change it here only.

    Args:
        page_url: Page URL without fragment.
        anchor_id: Anchor id of the chunk.
        unit_id: Id of the unit the chunk belongs to.

    Returns:
        The URL to cite.
    """

    if anchor_id == unit_id:
        return page_url

    return f"{page_url}#{anchor_id}"


def unit_from_record(record: Mapping[str, object]) -> Unit:
    """Build a Unit from a decoded ``units.jsonl`` record.

    Args:
        record: Decoded JSON object.

    Returns:
        The corresponding Unit.

    Raises:
        ValueError: If a required field is missing.
    """

    for field in ("id", "url", "doc_type", "breadcrumb", "markdown"):
        if field not in record:
            raise ValueError(f"unit record is missing required field {field!r}")

    parent = record.get("parent_id")
    names = record.get("command_names")

    return Unit(
        id=str(record["id"]),
        url=str(record["url"]),
        doc_type=str(record["doc_type"]),
        breadcrumb=str(record["breadcrumb"]),
        parent_id=parent if isinstance(parent, str) else None,
        markdown=str(record["markdown"]),
        title=str(record.get("title", "")),
        command_names=tuple(str(n) for n in names) if isinstance(names, list) else (),
    )

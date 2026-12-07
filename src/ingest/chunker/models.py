"""Data containers shared by the chunking stages."""

from collections.abc import Mapping
from dataclasses import dataclass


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

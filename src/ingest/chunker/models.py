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

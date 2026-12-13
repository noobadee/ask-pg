"""Tests for chunker.sections and section labels on the default path."""

from ingest.chunker.models import Unit
from ingest.chunker.packer import PackerConfig, chunk_unit
from ingest.chunker.sections import label_groups, section_label, update_trail
from ingest.chunker.segmenter import Block
from ingest.chunker.tokens import WhitespaceTokenCounter

COUNTER = WhitespaceTokenCounter()
SMALL = PackerConfig(target_min=10, target_max=20, soft_max=40, oversize_flag=60)


def heading(title: str, level: int) -> Block:
    """Build a heading block."""
    return Block("heading", f"{'#' * level} {title}", None, level)


def para(count: int) -> Block:
    """Build a paragraph block with ``count`` words."""
    return Block("paragraph", " ".join(["w"] * count))


def test_update_trail_level_one_resets() -> None:
    trail = update_trail([(2, "A")], heading("Title", 1))

    assert trail == []


def test_update_trail_nests_deeper_and_replaces_same_level() -> None:
    trail = update_trail([], heading("A", 2))
    trail = update_trail(trail, heading("B", 3))
    assert section_label(trail) == "A > B"

    trail = update_trail(trail, heading("C", 2))
    assert section_label(trail) == "C"


def test_section_label_of_empty_trail_is_empty() -> None:
    assert section_label([]) == ""


def test_label_groups_uses_trail_before_each_groups_first_block() -> None:
    groups = [
        [heading("Title", 1), para(3), heading("Parameters", 2), para(3)],
        [para(3)],
        [heading("Notes", 2), para(3)],
    ]

    assert label_groups(groups) == ["", "Parameters", "Parameters"]


def test_label_groups_empty_input() -> None:
    assert label_groups([]) == []


def test_default_path_labels_a_chunk_that_starts_mid_section() -> None:
    items = "\n".join(f"- **`opt{i}`**\n\n  {' '.join(['w'] * 8)}" for i in range(6))
    unit = Unit(
        id="app-x",
        url="https://x/app-x.html",
        doc_type="client_app",
        breadcrumb="Reference > x",
        parent_id=None,
        markdown=f"# x\n\n## Options\n\n{items}\n",
    )

    chunks = chunk_unit(unit, COUNTER, SMALL)

    assert len(chunks) >= 2
    assert chunks[0].embed_text.startswith("Reference > x\n\n# x")
    assert chunks[1].embed_text.startswith("Reference > x > Options\n\n- **`opt")


def test_label_groups_starts_from_an_initial_trail() -> None:
    groups = [[para(3)], [heading("Notes", 2), para(3)], [para(3)]]

    labels = label_groups(groups, initial=[(2, "Memory")])

    assert labels == ["Memory", "Memory", "Notes"]

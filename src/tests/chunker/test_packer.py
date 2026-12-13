"""Tests for chunker.packer using a whitespace token counter."""

import pytest

from ingest.chunker.models import ChunkSpec, Unit
from ingest.chunker.packer import (
    PackerConfig,
    build_chunks,
    chunk_unit,
    inherit_anchors,
    pack_blocks,
)
from ingest.chunker.segmenter import Block
from ingest.chunker.tokens import WhitespaceTokenCounter

COUNTER = WhitespaceTokenCounter()
SMALL = PackerConfig(target_min=10, target_max=20, soft_max=40, oversize_flag=60)


def words(count: int) -> str:
    """Return ``count`` whitespace-separated words."""
    return " ".join(["w"] * count)


def para(count: int, anchor: str | None = None) -> Block:
    """Build a paragraph block with ``count`` tokens."""
    return Block("paragraph", words(count), anchor)


def heading(title: str = "H", level: int = 2, anchor: str | None = None) -> Block:
    """Build a one-token heading block."""
    return Block("heading", f"{'#' * level} {title}", anchor, level)


def specs(groups: list[list[Block]]) -> list[ChunkSpec]:
    """Wrap block groups as plain chunk specs."""
    return [ChunkSpec(tuple(group)) for group in groups]


def make_unit(markdown: str = "", breadcrumb: str = "Guide > Page") -> Unit:
    """Build a Unit for tests."""
    return Unit(
        id="page",
        url="https://example.org/docs/page.html",
        doc_type="admin",
        breadcrumb=breadcrumb,
        parent_id="guide",
        markdown=markdown,
        command_names=("cmd",),
    )


def test_config_rejects_unordered_limits() -> None:
    with pytest.raises(ValueError, match="limits must satisfy"):
        PackerConfig(target_min=500, target_max=100)


def test_small_unit_stays_in_one_group() -> None:
    blocks = [heading("T", 1), para(4), para(3)]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert groups == [blocks]


def test_new_group_starts_when_target_max_would_be_exceeded() -> None:
    blocks = [para(12), para(6), para(12)]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert [len(g) for g in groups] == [2, 1]


def test_group_below_target_min_keeps_absorbing_up_to_soft_max() -> None:
    blocks = [para(5), para(30)]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert groups == [blocks]


def test_soft_max_forces_a_new_group_even_below_target_min() -> None:
    blocks = [para(8), para(35)]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert [len(g) for g in groups] == [1, 1]


def test_heading_starts_new_group_once_target_min_reached() -> None:
    blocks = [para(12), heading("Next"), para(12)]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert [[b.kind for b in g] for g in groups] == [
        ["paragraph"],
        ["heading", "paragraph"],
    ]


def test_heading_does_not_split_a_group_below_target_min() -> None:
    blocks = [para(3), heading("Next"), para(3)]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert len(groups) == 1


def test_heading_is_never_left_at_the_end_of_a_group() -> None:
    blocks = [para(18), heading("Tail"), para(35)]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert groups[0] == [blocks[0]]
    assert groups[1][0].kind == "heading"


def test_table_caption_stays_with_following_block() -> None:
    caption = Block("table_caption", "**Table: T**")
    blocks = [para(18), caption, para(35)]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert groups[1][0] is caption


def test_oversized_indivisible_block_is_emitted_alone() -> None:
    code = Block("code", "```\n" + words(100) + "\n```")
    blocks = [para(5), code, para(5)]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert [code] in groups
    assert sum(len(g) for g in groups) == 3


def test_small_last_group_is_merged_into_previous_when_it_fits() -> None:
    blocks = [para(18), para(18), para(3)]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert [len(g) for g in groups] == [1, 2]


def test_small_last_group_is_not_merged_when_it_would_exceed_soft_max() -> None:
    blocks = [para(38), para(3)]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert [len(g) for g in groups] == [1, 1]


def test_pack_blocks_preserves_order_and_covers_every_block() -> None:
    blocks = [
        heading("A"),
        para(15),
        para(15),
        heading("B"),
        para(25),
        para(4),
        para(30),
    ]

    groups = pack_blocks(blocks, COUNTER, SMALL)

    assert [b for g in groups for b in g] == blocks


def test_pack_blocks_empty_input() -> None:
    assert pack_blocks([], COUNTER, SMALL) == []


def test_inherit_anchors_fills_gaps_from_previous_anchor() -> None:
    blocks = [para(1), para(1, "a"), para(1), para(1, "b"), para(1)]

    result = inherit_anchors(blocks)

    assert [b.anchor_id for b in result] == [None, "a", "a", "b", "b"]


def test_build_chunks_prepends_breadcrumb_and_keeps_body_clean() -> None:
    unit = make_unit()

    chunks = build_chunks(
        unit, specs([[heading("T", 1, "page"), para(3)]]), COUNTER, SMALL
    )

    assert chunks[0].embed_text == "Guide > Page\n\n# T\n\nw w w"
    assert chunks[0].text == "# T\n\nw w w"
    assert chunks[0].token_count == COUNTER.count(chunks[0].embed_text)


def test_build_chunks_without_breadcrumb_embeds_body_only() -> None:
    chunks = build_chunks(make_unit(breadcrumb=""), specs([[para(2)]]), COUNTER, SMALL)

    assert chunks[0].embed_text == "w w"


def test_build_chunks_url_uses_fragment_unless_anchor_is_the_unit() -> None:
    unit = make_unit()

    chunks = build_chunks(
        unit, specs([[para(2, "page")], [para(2, "guc-x")], [para(2)]]), COUNTER, SMALL
    )

    assert chunks[0].url == "https://example.org/docs/page.html"
    assert chunks[1].url == "https://example.org/docs/page.html#guc-x"
    assert chunks[2].anchor_id == "page"


def test_build_chunks_ids_hash_and_metadata() -> None:
    unit = make_unit()

    chunks = build_chunks(unit, specs([[para(2)], [para(3)]]), COUNTER, SMALL)

    assert [c.chunk_id for c in chunks] == ["page:000", "page:001"]
    assert chunks[0].content_hash != chunks[1].content_hash
    assert chunks[0].parent_id == "guide"
    assert chunks[0].command_names == ("cmd",)
    assert chunks[0].doc_type == "admin"


def test_build_chunks_hash_is_stable_for_same_text() -> None:
    unit = make_unit()

    first = build_chunks(unit, specs([[para(2)]]), COUNTER, SMALL)
    second = build_chunks(unit, specs([[para(2)]]), COUNTER, SMALL)

    assert first[0].content_hash == second[0].content_hash


def test_build_chunks_flags_oversized_and_skips_empty_groups() -> None:
    chunks = build_chunks(make_unit(), specs([[], [para(100)]]), COUNTER, SMALL)

    assert len(chunks) == 1
    assert chunks[0].oversized is True


def test_chunk_unit_end_to_end_from_markdown() -> None:
    markdown = (
        "<!-- id:page -->\n\n# Title\n\n"
        f"{words(12)}\n\n"
        "<!-- id:page-sec -->\n\n## Section\n\n"
        f"- <!-- id:guc-a -->**`a`**\n\n  {words(12)}\n"
    )

    chunks = chunk_unit(make_unit(markdown), COUNTER, SMALL)

    assert [c.anchor_id for c in chunks] == ["page", "page-sec"]
    assert all("<!--" not in c.embed_text for c in chunks)
    assert chunks[1].url.endswith("#page-sec")


def test_build_chunks_adds_section_to_embedded_text_and_keeps_guc_name() -> None:
    spec = ChunkSpec((para(3, "guc-x"),), guc_name="x", section="Memory")

    chunks = build_chunks(make_unit(), [spec], COUNTER, SMALL)

    assert chunks[0].embed_text == "Guide > Page > Memory\n\nw w w"
    assert chunks[0].text == "w w w"
    assert chunks[0].guc_name == "x"


def test_build_chunks_section_without_breadcrumb_is_used_alone() -> None:
    spec = ChunkSpec((para(2),), section="Memory")

    chunks = build_chunks(make_unit(breadcrumb=""), [spec], COUNTER, SMALL)

    assert chunks[0].embed_text == "Memory\n\nw w"

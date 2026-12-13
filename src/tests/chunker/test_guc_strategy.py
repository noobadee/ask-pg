"""Tests for the GUC strategy and the strategy dispatcher."""

from ingest.chunker.models import Chunk, Unit
from ingest.chunker.packer import PackerConfig, prepare_blocks
from ingest.chunker.pipeline import chunk_unit_with_strategy
from ingest.chunker.segmenter import Block, parse_blocks
from ingest.chunker.strategies.guc import guc_name, guc_specs, is_guc_entry, is_guc_unit
from ingest.chunker.tokens import WhitespaceTokenCounter

COUNTER = WhitespaceTokenCounter()
SMALL = PackerConfig(target_min=10, target_max=20, soft_max=40, oversize_flag=60)
PAGE_URL = "https://www.postgresql.org/docs/18/runtime-config-resource.html"

GUC_MARKDOWN = """\
<!-- id:runtime-config-resource -->

# Resource Consumption

<!-- id:runtime-config-resource-memory -->

## Memory

- <!-- id:guc-shared-buffers -->**`shared_buffers` (`integer`)**

  Sets the amount of memory the database server uses for shared memory buffers.

  If you have a dedicated database server with 1GB or more of RAM, use 25%.
- <!-- id:guc-huge-pages -->**`huge_pages` (`enum`)**

  Controls whether huge pages are requested for the main shared memory area.

<!-- id:runtime-config-resource-disk -->

## Disk

- <!-- id:guc-temp-file-limit -->**`temp_file_limit` (`integer`)**

  Specifies the maximum amount of disk space that a process can use.
"""


def make_unit(markdown: str, unit_id: str = "runtime-config-resource") -> Unit:
    """Build a Unit for tests."""
    return Unit(
        id=unit_id,
        url=PAGE_URL,
        doc_type="admin",
        breadcrumb="Server Administration > Resource Consumption",
        parent_id="runtime-config",
        markdown=markdown,
    )


def chunks_for(markdown: str) -> list[Chunk]:
    """Chunk markdown through the dispatcher with the test limits."""
    return chunk_unit_with_strategy(make_unit(markdown), COUNTER, SMALL)


def test_is_guc_entry_needs_list_item_with_own_guc_anchor() -> None:
    entry = Block("list_item", "- **`a`**", "guc-a")

    assert is_guc_entry(entry)
    assert not is_guc_entry(Block("list_item", "- plain", "some-id"))
    assert not is_guc_entry(Block("list_item", "- plain", None))
    assert not is_guc_entry(Block("paragraph", "text", "guc-a"))


def test_is_guc_unit_detects_entries_in_parsed_markdown() -> None:
    assert is_guc_unit(parse_blocks(GUC_MARKDOWN))
    assert not is_guc_unit(parse_blocks("# Title\n\nSome text.\n"))


def test_guc_name_is_first_backticked_token() -> None:
    block = Block("list_item", "- **`work_mem` (`integer`)**\n\n  text", "guc-work-mem")

    assert guc_name(block) == "work_mem"


def test_guc_name_falls_back_to_anchor() -> None:
    block = Block("list_item", "- **max wal size**\n\n  text", "guc-max-wal-size")

    assert guc_name(block) == "max_wal_size"


def test_each_entry_becomes_exactly_one_chunk_with_its_name() -> None:
    chunks = chunks_for(GUC_MARKDOWN)

    assert [c.guc_name for c in chunks] == [
        "shared_buffers",
        "huge_pages",
        "temp_file_limit",
    ]
    assert chunks[0].text.startswith("- **`shared_buffers` (`integer`)**")
    assert "25%" in chunks[0].text
    assert "huge pages" not in chunks[0].text


def test_entry_chunks_cite_their_own_anchor() -> None:
    chunks = chunks_for(GUC_MARKDOWN)

    assert chunks[0].anchor_id == "guc-shared-buffers"
    assert chunks[0].url == f"{PAGE_URL}#guc-shared-buffers"
    assert chunks[2].url == f"{PAGE_URL}#guc-temp-file-limit"


def test_section_heading_is_in_embedded_text_but_not_in_body() -> None:
    chunks = chunks_for(GUC_MARKDOWN)

    assert chunks[0].embed_text.startswith(
        "Server Administration > Resource Consumption > Memory\n\n- **`shared_buffers`"
    )
    assert chunks[2].embed_text.startswith(
        "Server Administration > Resource Consumption > Disk\n\n- **`temp_file_limit`"
    )
    assert all("## " not in c.text for c in chunks)


def test_intro_prose_before_first_entry_is_kept_in_its_own_chunk() -> None:
    markdown = (
        "<!-- id:p -->\n\n# Page\n\nThese settings control resources and defaults.\n\n"
        "## Memory\n\n- <!-- id:guc-a -->**`a` (`integer`)**\n\n  About a.\n"
    )

    chunks = chunks_for(markdown)

    assert [c.guc_name for c in chunks] == [None, "a"]
    assert "control resources" in chunks[0].text
    assert chunks[0].text.startswith("# Page")
    assert "## Memory" not in chunks[0].text


def test_prose_after_the_last_entry_is_kept() -> None:
    markdown = (
        "# Page\n\n- <!-- id:guc-a -->**`a` (`integer`)**\n\n  About a.\n\n"
        "## Notes\n\nClosing remarks about these settings.\n"
    )

    chunks = chunks_for(markdown)

    assert [c.guc_name for c in chunks] == ["a", None]
    assert "Closing remarks" in chunks[1].text


def test_plain_list_item_after_an_entry_is_not_a_guc_chunk() -> None:
    markdown = "# Page\n\n- <!-- id:guc-a -->**`a` (`integer`)**\n\n  About a.\n- plain bullet\n"

    chunks = chunks_for(markdown)

    assert [c.guc_name for c in chunks] == ["a", None]
    assert chunks[1].text == "- plain bullet"


def test_section_trail_nests_and_resets() -> None:
    markdown = (
        "# Page\n\n## A\n\n### B\n\n- <!-- id:guc-x -->**`x`**\n\n  X.\n\n"
        "## C\n\n- <!-- id:guc-y -->**`y`**\n\n  Y.\n"
    )

    chunks = chunks_for(markdown)

    assert chunks[0].embed_text.startswith(
        "Server Administration > Resource Consumption > A > B"
    )
    assert chunks[1].embed_text.startswith(
        "Server Administration > Resource Consumption > C\n"
    )


def test_large_entry_stays_one_chunk_and_is_flagged() -> None:
    long_text = " ".join(["word"] * 100)
    markdown = f"# Page\n\n- <!-- id:guc-big -->**`big`**\n\n  {long_text}\n"

    chunks = chunks_for(markdown)

    assert len(chunks) == 1
    assert chunks[0].guc_name == "big"
    assert chunks[0].oversized


def test_only_heading_lines_are_dropped() -> None:
    chunks = chunks_for(GUC_MARKDOWN)

    body = " ".join(c.text for c in chunks)
    for phrase in (
        "Sets the amount of memory",
        "use 25%.",
        "huge pages are requested",
        "maximum amount of disk space",
    ):
        assert phrase in body
    assert "Resource Consumption" not in body
    assert "<!--" not in body


def test_non_guc_unit_uses_the_default_strategy() -> None:
    markdown = (
        "# Page\n\nSome plain documentation text.\n\n## Part\n\nMore text here.\n"
    )

    chunks = chunks_for(markdown)

    assert len(chunks) == 1
    assert chunks[0].guc_name is None
    assert chunks[0].text.startswith("# Page")


def test_guc_specs_reflect_blocks_from_prepare_blocks() -> None:
    blocks = prepare_blocks(GUC_MARKDOWN, COUNTER, SMALL)

    specs = guc_specs(blocks, COUNTER, SMALL)

    assert [s.guc_name for s in specs] == [
        "shared_buffers",
        "huge_pages",
        "temp_file_limit",
    ]
    assert [s.section for s in specs] == ["Memory", "Memory", "Disk"]


def test_prose_between_entries_keeps_the_section_label() -> None:
    markdown = (
        "# Page\n\n## Memory\n\n- <!-- id:guc-a -->**`a` (`integer`)**\n\n  About a.\n\n"
        "Smaller values of a reduce extra I/O.\n"
    )

    chunks = chunks_for(markdown)

    assert [c.guc_name for c in chunks] == ["a", None]
    assert chunks[1].text == "Smaller values of a reduce extra I/O."
    assert chunks[1].embed_text.startswith(
        "Server Administration > Resource Consumption > Memory"
    )


def test_run_that_contains_its_own_heading_extends_the_label() -> None:
    markdown = (
        "# Page\n\n## Memory\n\n- <!-- id:guc-a -->**`a`**\n\n  About a.\n\n"
        "### Tuning\n\nSome tuning advice for these settings.\n"
    )

    chunks = chunks_for(markdown)

    assert chunks[1].text.startswith("### Tuning")
    assert chunks[1].embed_text.startswith(
        "Server Administration > Resource Consumption > Memory"
    )

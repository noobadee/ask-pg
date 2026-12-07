"""Tests for chunker.segmenter, using excerpts shaped like the real units."""

import logging

import pytest

from ingest.chunker.segmenter import Block, parse_blocks, strip_markers

GUC_PAGE = """\
<!-- id:runtime-config-resource -->

# Resource Consumption

<!-- id:runtime-config-resource-memory -->

## Memory

- <!-- id:guc-shared-buffers -->**`shared_buffers` (`integer`)**

  Sets the amount of memory the database server uses for shared memory buffers.

  If you have a dedicated database server with 1GB or more of RAM, use 25%.

  On systems with less than 1GB of RAM, a smaller percentage is appropriate.
- <!-- id:guc-huge-pages -->**`huge_pages` (`enum`)**

  Controls whether huge pages are requested for the main shared memory area.

  At present, this setting is supported only on Linux and Windows.
"""

REFENTRY = """\
<!-- id:sql-vacuum -->

# VACUUM

**VACUUM** — garbage-collect and optionally analyze a database

## Synopsis

```
VACUUM [ ( option [, ...] ) ] [ table_and_columns [, ...] ]

where option can be one of:

    FULL [ boolean ]

# not a heading, just a line inside the fence
    FREEZE [ boolean ]
```

## Description

`VACUUM` reclaims storage occupied by dead tuples.

## Parameters

- **`FULL`**

  Selects “full” vacuum, which can reclaim more space.
"""

FUNCTION_TABLE = """\
<!-- id:functions-math-op-table -->

**Table: Mathematical Operators**

- *numeric_type* `+` *numeric_type* → `numeric_type`

  Addition

  `2 + 3` → `5`
- `+` *numeric_type* → `numeric_type`

  Unary plus (no operation)

  `+ 3.5` → `3.5`
- `numeric` `^` `numeric` → `numeric`

  `double precision` `^` `double precision` → `double precision`

  Exponentiation

  `2 ^ 3` → `8`
"""


def kinds(blocks: list[Block]) -> list[str]:
    """Return the kind of each block, for compact assertions."""
    return [block.kind for block in blocks]


def test_parse_blocks_empty_input_returns_no_blocks() -> None:
    assert parse_blocks("") == []
    assert parse_blocks("\n\n  \n") == []


def test_heading_takes_preceding_standalone_marker_as_anchor() -> None:
    blocks = parse_blocks(GUC_PAGE)

    assert blocks[0] == Block(
        "heading", "# Resource Consumption", "runtime-config-resource", 1
    )
    assert blocks[1] == Block(
        "heading", "## Memory", "runtime-config-resource-memory", 2
    )


def test_guc_entries_are_one_list_item_each_with_inline_anchor() -> None:
    blocks = parse_blocks(GUC_PAGE)

    items = [block for block in blocks if block.kind == "list_item"]
    assert [item.anchor_id for item in items] == [
        "guc-shared-buffers",
        "guc-huge-pages",
    ]
    assert items[0].text.startswith("- **`shared_buffers` (`integer`)**")
    assert "25%" in items[0].text
    assert "smaller percentage" in items[0].text
    assert "huge pages" not in items[0].text


def test_markers_are_removed_from_block_text() -> None:
    blocks = parse_blocks(GUC_PAGE)

    assert all("<!--" not in block.text for block in blocks)


def test_fenced_synopsis_with_blank_lines_is_a_single_code_block() -> None:
    blocks = parse_blocks(REFENTRY)

    code_blocks = [block for block in blocks if block.kind == "code"]
    assert len(code_blocks) == 1
    assert code_blocks[0].is_atomic
    assert "FREEZE [ boolean ]" in code_blocks[0].text
    assert code_blocks[0].text.endswith("```")


def test_hash_line_inside_fence_is_not_a_heading() -> None:
    blocks = parse_blocks(REFENTRY)

    headings = [block.text for block in blocks if block.kind == "heading"]
    assert headings == ["# VACUUM", "## Synopsis", "## Description", "## Parameters"]


def test_refentry_block_order() -> None:
    blocks = parse_blocks(REFENTRY)

    assert kinds(blocks) == [
        "heading",
        "paragraph",
        "heading",
        "code",
        "heading",
        "paragraph",
        "heading",
        "list_item",
    ]


def test_fence_opened_on_list_item_line_keeps_column_zero_body() -> None:
    markdown = "- ```sql\nSELECT 1;\n\nSELECT 2;\n```\n- next item\n"

    blocks = parse_blocks(markdown)

    assert kinds(blocks) == ["list_item", "list_item"]
    assert "SELECT 2;" in blocks[0].text
    assert blocks[1].text == "- next item"


def test_top_level_fence_after_list_item_is_not_absorbed() -> None:
    markdown = "- item\n```\ncode\n```\n"

    blocks = parse_blocks(markdown)

    assert kinds(blocks) == ["list_item", "code"]


def test_function_table_caption_then_one_block_per_row() -> None:
    blocks = parse_blocks(FUNCTION_TABLE)

    assert kinds(blocks) == ["table_caption", "list_item", "list_item", "list_item"]
    assert blocks[0].anchor_id == "functions-math-op-table"
    assert blocks[0].text == "**Table: Mathematical Operators**"
    assert blocks[3].text.count("→") == 3
    assert "Exponentiation" in blocks[3].text


def test_pipe_table_is_a_single_atomic_block() -> None:
    markdown = "**Table: Sizes**\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n\nAfter.\n"

    blocks = parse_blocks(markdown)

    assert kinds(blocks) == ["table_caption", "table", "paragraph"]
    assert blocks[1].is_atomic
    assert blocks[1].text.count("\n") == 2


def test_admonition_is_atomic_and_spans_paragraphs() -> None:
    markdown = "> **Warning:** Be careful.\n>\n> Second paragraph.\n\nNormal text.\n"

    blocks = parse_blocks(markdown)

    assert kinds(blocks) == ["admonition", "paragraph"]
    assert blocks[0].is_atomic
    assert "Second paragraph." in blocks[0].text


def test_plain_blockquote_is_not_labelled_admonition() -> None:
    blocks = parse_blocks("> just a quote\n")

    assert kinds(blocks) == ["blockquote"]


def test_unterminated_fence_consumes_rest_and_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    markdown = "```\nnever closed\n\nstill code\n"

    with caplog.at_level(logging.WARNING, logger="chunker.segmenter"):
        blocks = parse_blocks(markdown)

    assert kinds(blocks) == ["code"]
    assert "still code" in blocks[0].text
    assert "Unterminated code fence" in caplog.text


def test_marker_inline_on_list_item_beats_pending_standalone_marker() -> None:
    markdown = "<!-- id:outer -->\n\n- <!-- id:inner -->item\n"

    blocks = parse_blocks(markdown)

    assert blocks[0].anchor_id == "inner"


def test_pending_marker_applies_only_to_the_next_block() -> None:
    markdown = "<!-- id:a -->\n\n# Title\n\nBody text.\n"

    blocks = parse_blocks(markdown)

    assert [block.anchor_id for block in blocks] == ["a", None]


@pytest.mark.parametrize("document", [GUC_PAGE, REFENTRY, FUNCTION_TABLE])
def test_no_non_whitespace_content_is_lost(document: str) -> None:
    blocks = parse_blocks(document)

    rebuilt = "".join("".join(block.text.split()) for block in blocks)
    expected = "".join(strip_markers(document).split())
    assert rebuilt == expected


def test_strip_markers_drops_marker_only_lines_and_inline_markers() -> None:
    text = "  <!-- id:x -->\n- <!-- id:guc-y -->**`y`**\nplain"

    assert strip_markers(text) == "- **`y`**\nplain"

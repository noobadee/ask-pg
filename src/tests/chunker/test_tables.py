"""Tests for ingestd.chunker.tables."""

from ingest.chunker.models import Unit
from ingest.chunker.packer import PackerConfig, chunk_unit
from ingest.chunker.segmenter import Block
from ingest.chunker.tables import split_oversized_tables
from ingest.chunker.tokens import WhitespaceTokenCounter

COUNTER = WhitespaceTokenCounter()
SMALL = PackerConfig(target_min=10, target_max=20, soft_max=40, oversize_flag=60)
HEADER = ["| Code | Name |", "|---|---|"]


def data_rows(count: int, words_per_row: int = 4) -> list[str]:
    """Build table rows whose token count is words_per_row each."""
    return [f"| r{i} {'w ' * (words_per_row - 3)}| n{i} |" for i in range(count)]


def table_block(
    rows: list[str], anchor: str | None = None, header: bool = True
) -> Block:
    """Build a pipe-table block."""
    lines = [*HEADER, *rows] if header else rows
    return Block("table", "\n".join(lines), anchor)


def split(blocks: list[Block]) -> list[Block]:
    """Run the splitter with the test limits."""
    return split_oversized_tables(blocks, COUNTER, SMALL.soft_max, SMALL.target_max)


def test_table_within_limit_is_unchanged_with_its_caption() -> None:
    caption = Block("table_caption", "**Table: T**", "t")
    table = table_block(data_rows(3))

    assert split([caption, table]) == [caption, table]


def test_oversized_table_is_split_into_parts_that_repeat_the_header() -> None:
    rows = data_rows(30)

    parts = split([table_block(rows)])

    assert len(parts) >= 2
    assert all(part.kind == "table" and part.is_atomic for part in parts)
    assert all(part.text.startswith("\n".join(HEADER)) for part in parts)


def test_split_keeps_every_row_once_and_in_order() -> None:
    rows = data_rows(30)

    parts = split([table_block(rows)])

    rebuilt = [line for part in parts for line in part.text.split("\n")[2:]]
    assert rebuilt == rows


def test_parts_are_balanced_and_within_soft_max() -> None:
    parts = split([table_block(data_rows(60))])

    sizes = [COUNTER.count(part.text) for part in parts]
    assert all(size <= SMALL.soft_max for size in sizes)
    assert min(sizes) >= SMALL.target_min
    assert max(sizes) - min(sizes) <= 8


def test_caption_is_folded_into_every_part_and_anchor_is_kept() -> None:
    caption = Block("table_caption", "**Table: Error Codes**", "errcodes-table")
    table = table_block(data_rows(30), anchor=None)

    parts = split([caption, table])

    assert all(
        part.text.startswith("**Table: Error Codes**\n\n| Code | Name |")
        for part in parts
    )
    assert {part.anchor_id for part in parts} == {"errcodes-table"}
    assert all(part.kind == "table" for part in parts)


def test_table_without_separator_splits_rows_without_header() -> None:
    rows = data_rows(30)

    parts = split([table_block(rows, header=False)])

    assert len(parts) >= 2
    assert [line for part in parts for line in part.text.split("\n")] == rows


def test_table_with_a_single_data_row_cannot_be_split() -> None:
    table = table_block(["| " + "w " * 80 + "| x |"])

    assert split([table]) == [table]


def test_caption_not_followed_by_a_table_is_left_alone() -> None:
    caption = Block("table_caption", "**Table: T**")
    paragraph = Block("paragraph", "text")

    assert split([caption, paragraph]) == [caption, paragraph]


def test_other_blocks_pass_through_in_order() -> None:
    heading = Block("heading", "## H", None, 2)
    code = Block("code", "```\nx\n```")
    paragraph = Block("paragraph", "text")

    result = split([heading, table_block(data_rows(30)), code, paragraph])

    assert result[0] == heading
    assert result[-2:] == [code, paragraph]


def test_chunk_unit_splits_a_huge_table_into_header_carrying_chunks() -> None:
    caption = "**Table: Key Words**"
    table = "\n".join([*HEADER, *data_rows(60)])
    unit = Unit(
        id="kw",
        url="https://x/kw.html",
        doc_type="appendix_misc",
        breadcrumb="Appendix > Key Words",
        parent_id=None,
        markdown=f"<!-- id:kw -->\n\n# Key Words\n\n<!-- id:kw-table -->\n\n{caption}\n\n{table}\n",
    )

    chunks = chunk_unit(unit, COUNTER, SMALL)

    table_chunks = [c for c in chunks if "| Code | Name |" in c.text]
    assert len(table_chunks) >= 3
    assert all(c.token_count <= SMALL.soft_max + 10 for c in chunks)
    assert not any(c.oversized for c in chunks)
    assert table_chunks[0].anchor_id == "kw"
    assert {c.anchor_id for c in table_chunks[1:]} == {"kw-table"}

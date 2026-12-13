"""Heading trails: which section of a unit a chunk belongs to.

The breadcrumb of a unit stops at the unit's own title. Inside a long unit
a chunk that starts mid-section (for example in the middle of the
``Parameters`` list of a command page) would otherwise carry no hint of the
section it came from. The helpers here compute that hint.
"""

from ingest.chunker.segmenter import Block

Trail = list[tuple[int, str]]


def update_trail(trail: Trail, heading: Block) -> Trail:
    """Return the heading trail after passing ``heading``.

    Level 1 (the unit title) resets the trail, since it is already part of
    the breadcrumb. A heading replaces any heading of the same or deeper
    level.

    Args:
        trail: Current trail as (level, title) pairs.
        heading: A heading block.

    Returns:
        The updated trail (a new list).
    """

    level = heading.level or 0

    if level < 2:
        return []

    kept = [(depth, title) for depth, title in trail if depth < level]

    return [*kept, (level, heading.text.lstrip("#").strip())]


def section_label(trail: Trail) -> str:
    """Join the titles of a trail into one label such as ``A > B``."""

    return " > ".join(title for _, title in trail)


def label_groups(groups: list[list[Block]], initial: Trail | None = None) -> list[str]:
    """Compute the section label in force at the start of each group.

    The label of a group is the heading trail *before* its first block, so
    a group that starts with a heading does not repeat that heading.

    Args:
        groups: Consecutive block groups covering a unit (or a part of it)
            in order.
        initial: Trail in force before the first group, for groups that
            cover only part of a unit.

    Returns:
        One label per group (empty string when no sub-section applies).
    """

    trail: Trail = list(initial) if initial else []
    labels: list[str] = []

    for group in groups:
        labels.append(section_label(trail))

        for block in group:
            if block.kind == "heading":
                trail = update_trail(trail, block)

    return labels

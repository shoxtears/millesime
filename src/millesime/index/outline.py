"""Infer the list structure of French statutory text from the markers that start its lines.

The levels have no fixed order ("A." is sometimes above "I.", sometimes below "1."), so a marker
of a kind already open is a sibling at that level, and a new kind opens a level below.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from millesime.index.blocks import Block

_SUFFIX = (
    r"(?:\s?(?:bis|ter|quater|quinquies|sexies|septies|octies|nonies|decies|undecies|duodecies"
    r"|terdecies|quaterdecies|quindecies)\b)?"
)
# Order matters: "I." is a roman numeral before it is a capital letter. The capital letters stop
# at H, and may not be followed by digits, so that "L. 16" is read as an article number.
_MARKERS = (
    ("roman", re.compile(rf"([IVX]+{_SUFFIX})\s*(?:\.\s*[-\u2013\u2014]?|[-\u2013\u2014)])")),
    (
        "capital",
        re.compile(
            rf"([A-H]{_SUFFIX})\s*(?:\.\s*[-\u2013\u2014]?|[-\u2013\u2014)])(?!\s*\d|[A-Z]\.)"
        ),
    ),
    ("degree", re.compile(rf"(\d{{1,3}}\s?°{_SUFFIX})(?!\w)")),
    ("number", re.compile(rf"(\d{{1,3}}{_SUFFIX})\s*(?:\.(?!\d)|\))")),
    ("letter", re.compile(rf"([a-z]{_SUFFIX}|([a-z])\2(?=\)))\s*(?:\.(?![a-z]\.)|\))")),
    ("dash", re.compile(r"([-\u2013\u2014•])")),
)


@dataclass(frozen=True, slots=True)
class Node:
    kind: str
    label: str
    start: int
    """Index of the block that carries the marker."""
    intro: int | None
    """Index of the block that introduces the list this unit belongs to."""


def outline(blocks: Sequence[Block]) -> list[tuple[Node, ...]]:
    """For each block, the units that enclose it, outermost first."""
    open_units: list[Node] = []
    stacks: list[tuple[Node, ...]] = []
    for index, block in enumerate(blocks):
        found = None if block.table is not None else _marker(block.text)
        # A dash item is one line: whatever follows it without a dash belongs to the level above.
        if open_units and open_units[-1].kind == "dash" and (found is None or found[0] != "dash"):
            open_units.pop()
        if found is not None:
            kind, label = found
            level = next((i for i, node in enumerate(open_units) if node.kind == kind), None)
            if level is None:
                intro = index - 1 if index else None
                # At the top level, only a line that announces a list introduces it.
                if not open_units and intro is not None and not blocks[intro].text.endswith(":"):
                    intro = None
            else:
                intro = open_units[level].intro
                del open_units[level:]
            open_units.append(Node(kind, label, index, intro))
        stacks.append(tuple(open_units))
    return stacks


def _marker(text: str) -> tuple[str, str] | None:
    for kind, pattern in _MARKERS:
        if found := pattern.match(text):
            return kind, "" if kind == "dash" else " ".join(found.group(1).split())
    return None

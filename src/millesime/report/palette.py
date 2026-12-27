"""One colour and marker per arm and system, the same in every figure.

The colours are slots of a palette validated for colour-vision deficiency. Every figure also
labels its series directly and gives each its own marker, so none depends on colour.
"""

from typing import NamedTuple


class Style(NamedTuple):
    colour: str
    marker: str


SURFACE = "#ffffff"
INK = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"

STYLES: dict[str, Style] = {
    "regex-lookup": Style("#666666", "X"),
    "static-dense": Style("#ee7fac", "v"),
    "bm25": Style("#f2a600", "s"),
    "dense": Style("#00b894", "^"),
    "hybrid": Style("#6a4ce2", "D"),
    "hybrid+rerank": Style("#257de0", "o"),
    "hybrid+rerank+tuned": Style("#008a17", "P"),
    "closed_book": Style("#666666", "s"),
    "single_pass": Style("#257de0", "o"),
    "agent": Style("#f47230", "^"),
    "final": Style("#008a17", "D"),
}

OUTCOMES: dict[str, str] = {"right": "#257de0", "wrong": "#f47230", "none": "#cfcfcf"}
"""The parts of the comparison bars. Blue, orange and a light grey stay apart without red-green
vision, and in print."""

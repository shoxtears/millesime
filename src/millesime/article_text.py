"""The one text of a version that quotes and gold spans refer to.

The upstream plain text adds spaces around links and glues table cells together, so that a
quote taken from a chunk would not match it. This text is built from the lines the chunks use.
"""

from millesime.index.blocks import parse_blocks
from millesime.quantities import normalise


def article_text(body_html: str, body_text: str) -> str:
    """The lines of the article joined by one space. `body_text` stands in for absent markup."""
    return " ".join(_lines(body_html, body_text))


def article_lines(body_html: str, body_text: str) -> list[tuple[int, int]]:
    """Start and end of each paragraph or table row inside `article_text`."""
    spans: list[tuple[int, int]] = []
    start = 0
    for line in _lines(body_html, body_text):
        spans.append((start, start + len(line)))
        start += len(line) + 1
    return spans


def _lines(body_html: str, body_text: str) -> list[str]:
    blocks = parse_blocks(body_html, body_text)
    return [line for block in blocks if (line := normalise(block.text))]

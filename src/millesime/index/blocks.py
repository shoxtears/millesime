"""Cut the HTML of an article into its lines: paragraphs, and one line per table row."""

import html
import re
from dataclasses import dataclass

# Only these names are tags. The corpus contains literal text such as "<DA    1° ..." or "imp<CB>ts"
# that an HTML parser would swallow, so anything else stays in the text.
_TAG = re.compile(
    r"<(/?)(p|br|div|center|table|tbody|thead|tfoot|tr|td|th|caption|ul|ol|li"
    r"|a|sup|sub|font|b|strong|em|i|u|span|col|colgroup)(?![\w-])[^<>]*>",
    re.IGNORECASE,
)
_INLINE = frozenset({"a", "sup", "sub", "font", "b", "strong", "em", "i", "u", "span"})
_LINE_TAGS = frozenset({"p", "br", "div", "tr"})
# Non-breaking spaces are not in this class: they are part of the text.
_ASCII_SPACE = re.compile(r"[ \t\r\n\f\v]+")
# A marker in the middle of a paragraph, for the few texts that have no block tags at all.
_INLINE_MARKER = re.compile(r"(?<=[.;:]) +(?=(?:\d{1,2}°|\d{1,2}\.|[a-z]\)|[IVX]+\.) )")


@dataclass(frozen=True, slots=True)
class Block:
    text: str
    table: int | None = None


def parse_blocks(markup: str, fallback: str) -> list[Block]:
    """The non-empty lines of an article, in order. `fallback` is used when there is no markup."""
    source = markup or html.escape(fallback, quote=False)
    reader = _Reader()
    position = 0
    for tag in _TAG.finditer(source):
        reader.text(source[position : tag.start()])
        reader.tag(tag.group(2).lower(), closing=bool(tag.group(1)))
        position = tag.end()
    reader.text(source[position:])
    reader.end_row()
    reader.flush()
    if any(tag.group(2).lower() in _LINE_TAGS for tag in _TAG.finditer(source)):
        return reader.blocks
    return [
        Block(part, block.table) for block in reader.blocks for part in _split_markers(block.text)
    ]


def _split_markers(text: str) -> list[str]:
    return _INLINE_MARKER.split(text)


class _Reader:
    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self._buffer: list[str] = []
        self._cells: list[str] | None = None
        self._tables = 0
        self._depth = 0

    def text(self, raw: str) -> None:
        if raw:
            self._buffer.append(html.unescape(raw))

    def tag(self, name: str, *, closing: bool) -> None:
        if name in _INLINE:
            return
        if name == "table":
            self.end_row()
            self.flush()
            self._depth += -1 if closing else 1
            self._tables += 0 if closing else 1
        elif name == "tr":
            self.end_row()
            self.flush()
            self._cells = None if closing else []
        elif name in ("td", "th") and self._cells is not None:
            if closing:
                self._cells.append(self._take())
        elif self._cells is not None:
            self._buffer.append(" ")
        else:
            self.flush()

    def end_row(self) -> None:
        if self._cells is None:
            return
        rest = self._take()
        cells = [*self._cells, rest] if rest else self._cells
        self._cells = None
        if any(cells):
            self._add(" | ".join(cells).strip())

    def flush(self) -> None:
        if self._cells is None and (text := self._take()):
            self._add(text)

    def _take(self) -> str:
        text = _ASCII_SPACE.sub(" ", "".join(self._buffer)).strip()
        self._buffer.clear()
        return text

    def _add(self, text: str) -> None:
        self.blocks.append(Block(text, self._tables if self._depth > 0 else None))

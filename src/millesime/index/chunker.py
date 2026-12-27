"""Split an article into chunks small enough to embed, along its own structure.

No database and no model here: the token counter is passed in.
"""

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import groupby
from typing import Protocol

from millesime.data.corpus import CODE_NAMES
from millesime.index.blocks import Block, parse_blocks
from millesime.index.outline import Node, outline

MAX_TOKENS = 512
# Leaves at least two thirds of a chunk for the text of the law.
MAX_PREFIX_TOKENS = 160

_SENTENCE_END = re.compile(r"(?<=[.;:!?]) +(?=[A-ZÀ-ÖØ-Þ0-9«(\u2013\u2014-])")

CountTokens = Callable[[str], int]


class ArticleSource(Protocol):
    @property
    def code_id(self) -> str: ...
    @property
    def num(self) -> str: ...
    @property
    def section_path(self) -> str: ...
    @property
    def body_html(self) -> str: ...
    @property
    def body_text(self) -> str: ...


@dataclass(frozen=True, slots=True)
class Chunk:
    position: int
    path: str
    """Markers of the units that contain the whole chunk, such as `I > 1° > a`."""
    prefix: str
    body: str
    """Verbatim text of the article; runs of ASCII white space are reduced to one space."""

    @property
    def text(self) -> str:
        """What is embedded and indexed."""
        return f"{self.prefix}\n{self.body}"


@dataclass(frozen=True, slots=True)
class _Piece:
    """A block, or part of one when the block alone is too long."""

    text: str
    block: int
    glue: str = " "
    """What joins this piece to the previous one of the same block."""


def chunk_article(version: ArticleSource, count_tokens: CountTokens) -> list[Chunk]:
    """Chunks in reading order; their bodies put together give back the article."""
    blocks = parse_blocks(version.body_html, version.body_text)
    article = _Article(version, blocks, count_tokens)
    pieces = [_Piece(block.text, index) for index, block in enumerate(blocks)]
    return [article.chunk(position, run) for position, run in enumerate(article.pack(pieces, 0))]


def _body(pieces: Sequence[_Piece]) -> str:
    parts: list[str] = []
    for previous, piece in zip([None, *pieces], pieces, strict=False):
        if previous is not None:
            parts.append(piece.glue if piece.block == previous.block else "\n")
        parts.append(piece.text)
    return "".join(parts)


class _Article:
    def __init__(
        self, version: ArticleSource, blocks: Sequence[Block], count_tokens: CountTokens
    ) -> None:
        self._blocks = blocks
        self._stacks = outline(blocks)
        self._count = count_tokens
        head = f"{CODE_NAMES.get(version.code_id, version.code_id)}, article {version.num}"
        self._head = head
        self._sections = " > ".join(version.section_path.split(" > ")[-2:])
        self._prefix = cache(self._build_prefix)

    def pack(self, pieces: list[_Piece], depth: int) -> list[list[_Piece]]:
        """Group consecutive sibling units at `depth`; open the units that are too long."""
        units = list(self._units(pieces, depth))
        runs: list[list[_Piece]] = []
        start = 0
        while start < len(units):
            count = self._longest_fit(units, start)
            if count:
                runs.append([piece for unit in units[start : start + count] for piece in unit])
            elif len({piece.block for piece in units[start]}) > 1:
                runs += self.pack(units[start], depth + 1)
            else:
                runs += self._split(units[start][0])
            start += max(count, 1)
        return runs

    def _longest_fit(self, units: Sequence[list[_Piece]], start: int) -> int:
        """How many units from `start` fit in one chunk.

        Doubling then bisecting: adding one unit at a time would tokenise a long article's chunk
        again for each of its lines.
        """

        def fits(count: int) -> bool:
            return self._fits([piece for unit in units[start : start + count] for piece in unit])

        limit = len(units) - start
        low, high = 0, 1
        while high <= limit and fits(high):
            low, high = high, high * 2
        high = min(high, limit + 1)
        while high - low > 1:
            middle = (low + high) // 2
            if fits(middle):
                low = middle
            else:
                high = middle
        return low

    def chunk(self, position: int, pieces: Sequence[_Piece]) -> Chunk:
        path = self._path(pieces)
        return Chunk(position, path, self._prefix_of(pieces), _body(pieces))

    def _units(self, pieces: list[_Piece], depth: int) -> Iterable[list[_Piece]]:
        def unit(piece: _Piece) -> tuple[bool, int]:
            stack = self._stacks[piece.block]
            return (True, stack[depth].start) if depth < len(stack) else (False, piece.block)

        return (list(group) for _, group in groupby(pieces, unit))

    def _split(self, piece: _Piece) -> list[list[_Piece]]:
        """One block that is too long: cut at sentence ends, at words, then inside a word."""
        parts: list[_Piece] = []
        for sentence in _SENTENCE_END.split(piece.text):
            candidate = _Piece(sentence, piece.block)
            if self._fits([candidate]):
                parts.append(candidate)
                continue
            for word in sentence.split(" "):
                parts += self._cut(_Piece(word, piece.block))
        units = [[part] for part in parts]
        runs: list[list[_Piece]] = []
        start = 0
        while start < len(parts):
            # A part that cannot be cut further goes alone.
            count = max(self._longest_fit(units, start), 1)
            runs.append(parts[start : start + count])
            start += count
        return runs

    def _cut(self, word: _Piece) -> list[_Piece]:
        if len(word.text) < 2 or self._fits([word]):
            return [word]
        middle = len(word.text) // 2
        head, tail = word.text[:middle], word.text[middle:]
        return [
            *self._cut(_Piece(head, word.block, word.glue)),
            *self._cut(_Piece(tail, word.block, "")),
        ]

    def _fits(self, pieces: Sequence[_Piece]) -> bool:
        body = _body(pieces)
        # A token is never longer than this on average; spares tokenising a whole long article.
        if len(body) > MAX_TOKENS * 12:
            return False
        return self._count(f"{self._prefix_of(pieces)}\n{body}") <= MAX_TOKENS

    def _path(self, pieces: Sequence[_Piece]) -> str:
        stacks = [self._stacks[piece.block] for piece in pieces]
        common: list[Node] = []
        for level in zip(*stacks, strict=False):
            if any(node != level[0] for node in level):
                break
            common.append(level[0])
        return " > ".join(node.label for node in common if node.label)

    def _prefix_of(self, pieces: Sequence[_Piece]) -> str:
        first = pieces[0].block
        return self._prefix(first, self._path(pieces), self._intro(first), self._header(first))

    def _intro(self, block: int) -> int | None:
        """The line without which a chunk starting at `block` cannot be understood."""
        stack = self._stacks[block]
        if stack:
            unit = stack[-1]
            return unit.intro if unit.start == block else unit.start
        table = self._blocks[block].table
        if table is None:
            return None
        before = self._table_start(block) - 1
        return before if before >= 0 and self._blocks[before].text.endswith(":") else None

    def _table_start(self, block: int) -> int:
        table = self._blocks[block].table
        while block > 0 and self._blocks[block - 1].table == table:
            block -= 1
        return block

    def _header(self, block: int) -> int | None:
        if self._blocks[block].table is None:
            return None
        header = self._table_start(block)
        return header if header < block else None

    def _build_prefix(self, first: int, path: str, intro: int | None, header: int | None) -> str:
        """Too long a prefix loses words of the intro first, then the header, then the sections."""
        lines = [
            self._sections,
            path,
            self._blocks[intro].text if intro is not None and intro < first else "",
            self._blocks[header].text if header is not None and header != intro else "",
        ]
        for index in (2, 3, 0, 1):
            while lines[index] and self._count(self._join(lines)) > MAX_PREFIX_TOKENS:
                words = lines[index].split(" ")
                lines[index] = " ".join(words[: len(words) * 3 // 4])
        return self._join(lines)

    def _join(self, lines: Sequence[str]) -> str:
        return "\n".join([self._head, *filter(None, lines)])

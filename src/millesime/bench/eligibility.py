"""Find the amounts that changed between versions of an article and keep the unambiguous ones.

Gold values are computed here, by program. A filter that cannot tell drops the article: a
question with two right answers costs more than a smaller pool.
"""

import json
import math
import random
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from difflib import SequenceMatcher
from fractions import Fraction
from functools import cache, cached_property
from itertools import combinations
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from millesime.article_text import article_lines, article_text
from millesime.config import Settings
from millesime.data.corpus import CODE_NAMES, QUESTIONS_PATH, RawVersion, load_versions
from millesime.quantities import (
    Quantity,
    Unit,
    find_quantities,
    normalise,
    parse_quantity,
    same_quantity,
)
from millesime.store.intervals import Interval, resolve_intervals

# The date of the corpus, which the protocol calls "today".
FREEZE = date(2026, 8, 5)
# The consolidated code starts here; earlier intervals mix old and new francs.
WINDOW_START = date(1979, 7, 1)

_MIN_DAYS_IN_FORCE = 31
_MIN_BLOCK = 6
_MIN_WORDS = 8
_MAX_CHARS = 1200
_SHINGLE = 5
_JACCARD = 0.6
_MASK = "§"
_FRANCS_PER_EURO = Fraction("6.55957")
# How far a threshold converted to euros may be rounded and still be the same threshold.
_ROUNDING = Fraction(2, 100)
# How far from the official rate a threshold may move and still be the same sum in euros.
_RESTATEMENT = Fraction(3, 100)
# Below this many articles, starting processes costs more than it saves.
_PARALLEL_FROM = 500

Kind = Literal["same_unit", "currency_conversion", "other_unit"]
ChangeKind = Literal["amount", "restated_in_euros", "duration"]


class Side(BaseModel, frozen=True):
    """One side of a change. `valid_to` is the first day the version no longer applies."""

    version_id: str
    valid_from: date
    valid_to: date | None
    value: str
    unit: Unit
    span: str
    span_start: int
    span_end: int
    context: str


class Change(BaseModel, frozen=True):
    cid: str
    code_id: str
    num: str
    old: Side
    new: Side
    adjacent: bool
    kind: Kind


class ExclusionStep(BaseModel, frozen=True):
    """Articles that had something left before a filter, lost by it, and left after it."""

    name: str
    before: int
    removed: int
    after: int


@dataclass(frozen=True)
class _Passage:
    """The sentence or list item holding an amount, with the intro lines that open its list."""

    start: int
    end: int
    span: str
    context: str

    @property
    def text(self) -> str:
        return f"{self.context} {self.span}".strip()


@dataclass(frozen=True)
class _Line:
    start: int
    end: int
    marker: str | None


@dataclass
class _Document:
    """A version as the filters read it. The costly parts are computed only when asked for.

    `body` is the canonical text of the version, which all spans refer to.
    """

    source: RawVersion | None
    """Absent in worker processes, which only compare amounts."""
    body: str
    quantities: list[Quantity]

    @cached_property
    def cut_off(self) -> frozenset[int]:
        """Amounts that are only the end of a number, as `03 €` in `304 898, 03 €`."""
        return frozenset(
            index
            for index, q in enumerate(self.quantities)
            if q.raw[0].isdigit() and _NUMBER_HEAD.search(self.body, max(0, q.start - 4), q.start)
        )

    @property
    def version(self) -> RawVersion:
        assert self.source is not None, "only the text of this version was sent to the worker"
        return self.source

    @cached_property
    def signature(self) -> list[tuple[Fraction, Unit]]:
        return [(q.value, q.unit) for q in self.quantities]

    @cached_property
    def _tokenised(self) -> tuple[tuple[str, ...], dict[int, int]]:
        tokens: list[str] = []
        amount_at: dict[int, int] = {}
        cursor = 0
        for index, quantity in enumerate(self.quantities):
            tokens += _TOKEN.findall(self.body, cursor, quantity.start)
            amount_at[len(tokens)] = index
            tokens.append(_MASK)
            cursor = quantity.end
        tokens += _TOKEN.findall(self.body, cursor)
        return tuple(tokens), amount_at

    @property
    def tokens(self) -> tuple[str, ...]:
        """Words and punctuation, every amount masked."""
        return self._tokenised[0]

    @property
    def amount_at(self) -> dict[int, int]:
        """Token position of each masked amount, to its index in `quantities`."""
        return self._tokenised[1]

    @cached_property
    def lines(self) -> list[_Line]:
        return _lines(self.version, self.body)

    @cached_property
    def _line_starts(self) -> list[int]:
        return [line.start for line in self.lines]

    @cached_property
    def _contexts(self) -> dict[int, str]:
        return {}

    @cached_property
    def body_limits(self) -> bool:
        return _body_limits(self)

    @cached_property
    def _passages(self) -> dict[int, _Passage]:
        return {}

    @cached_property
    def _counts(self) -> dict[tuple[Fraction, Unit], int]:
        return {}

    def count(self, wanted: Quantity) -> int:
        """How many amounts of this version say the same as `wanted`."""
        key = (wanted.value, wanted.unit)
        if key not in self._counts:
            self._counts[key] = sum(same_quantity(wanted, q) for q in self.quantities)
        return self._counts[key]

    def passage(self, index: int) -> _Passage:
        if index not in self._passages:
            self._passages[index] = self._read_passage(self.quantities[index])
        return self._passages[index]

    def _read_passage(self, quantity: Quantity) -> _Passage:
        position = max(0, bisect_right(self._line_starts, quantity.start) - 1)
        line = self.lines[position]
        start, end = next(
            (s for s in _sentences(self.body, line) if s[0] <= quantity.start < s[1]),
            (line.start, line.end),
        )
        if position not in self._contexts:
            self._contexts[position] = " ".join(
                self.body[self.lines[i].start : self.lines[i].end]
                for i in _intros(self.lines, position, self.body)
            )
        # A sentence cut can fall inside a figure written with a full stop.
        end = max(end, quantity.end)
        return _Passage(start, end, self.body[start:end], self._contexts[position])


@dataclass(frozen=True)
class _Candidate:
    old: _Document
    new: _Document
    old_index: int
    new_index: int
    old_from: date
    old_to: date | None
    new_from: date
    new_to: date | None
    adjacent: bool

    def sides(self) -> Iterable[tuple[_Document, int, date, date | None]]:
        yield self.old, self.old_index, self.old_from, self.old_to
        yield self.new, self.new_index, self.new_from, self.new_to


@dataclass
class Screening:
    changes: list[Change]
    table: list[ExclusionStep]
    replaced_cids: frozenset[str]
    """Articles with a replaced amount before any filter: they can carry a dateless case."""
    _replaced: list[_Candidate]

    @cached_property
    def replaced_changes(self) -> list[Change]:
        """Built only on request: there are many times more of these than eligible changes."""
        return _changes(self._replaced)


def eligible_changes(
    versions: Sequence[RawVersion], *, fiscal_cids: Collection[str] | None = None
) -> list[Change]:
    """Changes that can carry a benchmark case, ordered by article then dates."""
    return screen(versions, fiscal_cids=fiscal_cids).changes


def exclusion_table(
    versions: Sequence[RawVersion], *, fiscal_cids: Collection[str] | None = None
) -> list[ExclusionStep]:
    return screen(versions, fiscal_cids=fiscal_cids).table


def is_clean(change: Change) -> bool:
    """True when no other amount of the passage moved, apart from a conversion to euros."""
    old, new = _other_amounts(change.old), _other_amounts(change.new)
    return len(old) == len(new) and all(map(_says_the_same, old, new))


def change_kind(change: Change) -> ChangeKind:
    """Whether the change is a new amount, francs written in euros, or a new duration."""
    if change.old.unit in _DURATIONS:
        return "duration"
    if change.kind == "currency_conversion":
        rate = _amount(change.old).value / _amount(change.new).value
        if abs(rate - _FRANCS_PER_EURO) <= _RESTATEMENT * _FRANCS_PER_EURO:
            return "restated_in_euros"
    return "amount"


def _amount(side: Side) -> Quantity:
    return parse_quantity(side.value, side.unit.value) or find_quantities(side.value)[0]


def _other_amounts(side: Side) -> list[Quantity]:
    found = find_quantities(f"{side.context} {side.span}")
    drawn = _amount(side)
    start = len(side.context) + 1
    position = next(
        i for i, q in enumerate(found) if q.start >= start - 1 and same_quantity(q, drawn)
    )
    return found[:position] + found[position + 1 :]


def _says_the_same(old: Quantity, new: Quantity) -> bool:
    if same_quantity(old, new):
        return True
    if (old.unit, new.unit) != (Unit.FRF, Unit.EUR):
        return False
    return abs(old.value / _FRANCS_PER_EURO - new.value) <= _ROUNDING * new.value


def fiscalqa_cids(data_dir: Path) -> frozenset[str]:
    """Articles of every temporal FiscalQA question, the out-of-scope ones included."""
    records = json.loads((data_dir / QUESTIONS_PATH).read_bytes())
    return frozenset(
        str(record["gold"]["article_cid"])
        for record in records
        if record.get("qid") != "_CANARY_" and record.get("regime") == "R3"
    )


def screen(
    versions: Sequence[RawVersion], *, fiscal_cids: Collection[str] | None = None
) -> Screening:
    """Apply the filters in order and count the articles each one empties."""
    excluded = fiscalqa_cids(Settings.load().data_dir) if fiscal_cids is None else set(fiscal_cids)
    intervals = resolve_intervals(versions)
    by_id = {v.version_id: v for v in versions}
    timelines = _timelines(intervals)
    documents: dict[str, _Document] = {}

    def document(version_id: str) -> _Document:
        if version_id not in documents:
            documents[version_id] = _read(by_id[version_id])
        return documents[version_id]

    table: list[ExclusionStep] = []
    articles = len({v.cid for v in versions})

    def record(name: str, remaining: int) -> None:
        nonlocal articles
        table.append(
            ExclusionStep(name=name, before=articles, removed=articles - remaining, after=remaining)
        )
        articles = remaining

    several = {cid: line for cid, line in timelines.items() if len(line) >= 2}
    record("two winning versions", len(several))
    candidates = _candidates(
        {cid: [(document(i.version_id), i) for i in line] for cid, line in several.items()}
    )
    record("amount replaced", len(candidates))
    replaced = [c for found in candidates.values() for c in found]

    def keep(name: str, accept: Callable[[str, _Candidate], bool]) -> None:
        nonlocal candidates
        candidates = {
            cid: kept
            for cid, found in candidates.items()
            if (kept := [c for c in found if accept(cid, c)])
        }
        record(name, len(candidates))

    keep("not in FiscalQA", lambda cid, _: cid not in excluded)
    keep("amount unique in both versions", lambda _, c: _is_unique(c))
    keep("same ordinals in the sentence", lambda _, c: _same_ordinals(c))
    keep(
        "no limiting nota",
        lambda _, c: not (_nota_limits(c.old.version.nota) or _nota_limits(c.new.version.nota)),
    )
    keep(
        "no clause limiting the article",
        lambda _, c: not (c.old.body_limits or c.new.body_limits),
    )
    keep(
        "no date condition in the passage",
        lambda _, c: not any(_has_date_condition(d.passage(n).text) for d, n, *_ in c.sides()),
    )
    keep(
        "31 days in force on both sides",
        lambda _, c: all(
            _days_in_force(start, end) >= _MIN_DAYS_IN_FORCE for *_, start, end in c.sides()
        ),
    )
    if candidates:
        index = _PassageIndex(
            (document(version_id), spans) for version_id, spans in _spans(intervals).items()
        )
        keep(
            "no near duplicate elsewhere",
            lambda cid, c: (
                not any(
                    index.has_twin(cid, d.passage(n).text, start, end)
                    for d, n, start, end in c.sides()
                )
            ),
        )
    else:
        record("no near duplicate elsewhere", 0)
    keep(
        "passage of usable length",
        lambda _, c: all(_usable_length(d.passage(n).text) for d, n, *_ in c.sides()),
    )
    return Screening(
        changes=_changes(c for found in candidates.values() for c in found),
        table=table,
        replaced_cids=frozenset(c.new.version.cid for c in replaced),
        _replaced=replaced,
    )


def _changes(candidates: Iterable[_Candidate]) -> list[Change]:
    changes = [_change(c) for c in candidates]
    return sorted(
        changes,
        key=lambda c: (c.cid, c.old.valid_from, c.new.valid_from, c.old.span_start,
                       c.new.span_start),
    )  # fmt: skip


def _change(candidate: _Candidate) -> Change:
    old, new = (
        _side(document, index, start, end) for document, index, start, end in candidate.sides()
    )
    version = candidate.new.version
    kind: Kind = "other_unit"
    if old.unit is new.unit:
        kind = "same_unit"
    elif {old.unit, new.unit} == {Unit.FRF, Unit.EUR}:
        kind = "currency_conversion"
    return Change(
        cid=version.cid,
        code_id=version.code_id,
        num=version.num,
        old=old,
        new=new,
        adjacent=candidate.adjacent,
        kind=kind,
    )


def _side(document: _Document, index: int, start: date, end: date | None) -> Side:
    quantity = document.quantities[index]
    passage = document.passage(index)
    return Side(
        version_id=document.version.version_id,
        valid_from=start,
        valid_to=end,
        value=_value(quantity),
        unit=quantity.unit,
        span=passage.span,
        span_start=passage.start,
        span_end=passage.end,
        context=passage.context,
    )


_UNIT_TAIL = re.compile(
    r"\s*(?:%|p\.\s?100|p\.\s?cent|pour\s+cent|€|euros?|(?-i:F)|francs?|ans?|années?|mois"
    r"|jours?|heures?)$",
    re.IGNORECASE,
)


_LINK_TAIL = re.compile(r"\s+(?:de|d')$")


def _value(quantity: Quantity) -> str:
    """The amount as written, without its unit when it still reads back that way."""
    bare = _LINK_TAIL.sub("", _UNIT_TAIL.sub("", quantity.raw))
    read = parse_quantity(bare, quantity.unit.value)
    return bare if read is not None and same_quantity(read, quantity) else quantity.raw


def _timelines(intervals: Sequence[Interval]) -> dict[str, list[Interval]]:
    """Per article, the longest interval up to the freeze of each winning version, by date."""
    longest: dict[tuple[str, str], Interval] = {}
    for interval in intervals:
        if interval.valid_from > FREEZE:
            continue
        key = (interval.cid, interval.version_id)
        if key not in longest or _days_in_force(
            interval.valid_from, interval.valid_to
        ) > _days_in_force(longest[key].valid_from, longest[key].valid_to):
            longest[key] = interval
    timelines: defaultdict[str, list[Interval]] = defaultdict(list)
    for interval in sorted(longest.values(), key=lambda i: (i.cid, i.valid_from)):
        timelines[interval.cid].append(interval)
    return timelines


def _spans(intervals: Sequence[Interval]) -> dict[str, list[Interval]]:
    spans: defaultdict[str, list[Interval]] = defaultdict(list)
    for interval in intervals:
        if interval.valid_from <= FREEZE:
            spans[interval.version_id].append(interval)
    return spans


def _days_in_force(start: date, end: date | None) -> int:
    """Days inside the window; zero or less for an interval that lies outside it."""
    return (min(end or FREEZE, FREEZE) - max(start, WINDOW_START)).days


# Reading a version

_TOKEN = re.compile(r"\w+|[^\w\s]")


def _read(version: RawVersion) -> _Document:
    body = article_text(version.html, version.text)
    breaks = [end for _, end in article_lines(version.html, version.text)]
    # A figure that ends one line and a unit that opens the next are not one amount.
    quantities = [
        q
        for q in find_quantities(body)
        if bisect_right(breaks, q.start) == bisect_left(breaks, q.end)
    ]
    return _Document(version, body, quantities)


_MARKERS = {
    "roman": r"[IVX]+(?: (?:bis|ter|quater))?\. ?(?:[-\u2013\u2014] )?",
    "upper": r"[A-HJ-UWYZ]\. ?(?:[-\u2013\u2014] )?",
    "digit": r"\d{1,2}(?: (?:bis|ter|quater))?\. ?(?:[-\u2013\u2014] )?",
    "degree": r"\d{1,2}(?: (?:bis|ter|quater))? ?° ",
    "letter": r"[a-z](?: (?:bis|ter))?(?:\)|\. ) ?",
    "dash": r"(?:[-\u2013\u2014•] |° )",
}
# From the outermost list level to the innermost.
_RANK = {name: rank for rank, name in enumerate([*_MARKERS, "row"])}
# How the canonical text separates the cells of a table row.
_CELL_BREAK = " | "
_INLINE_ITEM = re.compile(rf"(?<=[:;]) (?=(?:{'|'.join(_MARKERS.values())}))")
_SENTENCE_END = re.compile(r"(?<=[.!?]) (?=[A-ZÀÂÉÈÊÎÔÙÇ«\[]|\d{1,2}(?:°|\. ))")
_NOT_AN_END = re.compile(
    r"(?:^(?:[IVX]+|[A-Z]|\d{1,2}|[a-z])|(?:^|[ (])(?:art|al|cf|p|M|MM|L|R|D|n|ex))\.$"
)


def _sentences(body: str, line: _Line) -> Iterable[tuple[int, int]]:
    """The sentences of a line. A table row is read whole, so that its label stays with it."""
    start = line.start
    ends = () if line.marker == "row" else _SENTENCE_END.finditer(body, line.start, line.end)
    for match in ends:
        if _NOT_AN_END.search(body[start : match.start()]):
            continue
        yield start, match.start()
        start = match.end()
    yield start, line.end


def _lines(version: RawVersion, body: str) -> list[_Line]:
    """The paragraphs and table rows of the canonical text, cut again at inline list items."""
    lines: list[_Line] = []
    for start, end in article_lines(version.html, version.text):
        if _CELL_BREAK in body[start:end]:
            lines.append(_Line(start, end, "row"))
            continue
        for match in _INLINE_ITEM.finditer(body, start, end):
            lines.append(_Line(start, match.start(), _marker(body[start : match.start()])))
            start = match.end()
        lines.append(_Line(start, end, _marker(body[start:end])))
    return lines


def _marker(text: str) -> str | None:
    return next((name for name, form in _MARKERS.items() if re.match(form, text)), None)


def _intros(lines: list[_Line], position: int, body: str) -> list[int]:
    """Lines ending in a colon that open a list containing the line at `position`."""
    chain: list[int] = []
    current = lines[position].marker
    for index in range(position - 1, -1, -1):
        line = lines[index]
        ending = body[line.end - 1]
        if ending == ":" and (
            current is None or line.marker is None or _RANK[line.marker] < _RANK[current]
        ):
            chain.append(index)
            current = line.marker
        elif not (ending in ";,:" or (current is not None and line.marker is not None)):
            break
    return chain[::-1]


# Pairing amounts

_MONEY = {Unit.EUR, Unit.FRF}
_DURATIONS = {Unit.YEAR, Unit.MONTH, Unit.DAY, Unit.HOUR}


def _dimension(unit: Unit) -> str:
    """What an amount measures; only amounts of the same kind can replace one another."""
    if unit in _MONEY:
        return "money"
    return "duration" if unit in _DURATIONS else "percent"


def _replaces(old: Quantity, new: Quantity) -> bool:
    if _dimension(old.unit) != _dimension(new.unit):
        return False
    if {old.unit, new.unit} == {Unit.YEAR, Unit.MONTH}:
        months = [q.value * (12 if q.unit is Unit.YEAR else 1) for q in (old, new)]
        return months[0] != months[1]
    return not same_quantity(old, new)


_NUMBER_HEAD = re.compile(r"\d(?:\s[.,]\s?|[.,]\s)$")

_Pair = tuple[int, int, int, int]
"""Old version and new version by position in the timeline, then the amount of each."""


def _replacements(versions: list[tuple[str, list[Quantity]]]) -> list[_Pair]:
    """Every replaced amount between any two versions of one article, given as body and amounts."""
    documents = [_Document(None, body, quantities) for body, quantities in versions]
    found: list[_Pair] = []
    blocks: dict[tuple[tuple[str, ...], tuple[str, ...]], list[tuple[int, int, int]]] = {}
    for i, j in combinations(range(len(documents)), 2):
        old, new = documents[i], documents[j]
        # Without a different list of amounts there is nothing to replace.
        if not old.quantities or not new.quantities or old.signature == new.signature:
            continue
        key = (old.tokens, new.tokens)
        if key not in blocks:
            blocks[key] = _matching_blocks(*key)
        for a, b, size in blocks[key]:
            if size < _MIN_BLOCK:
                continue
            for offset in range(size):
                old_index = old.amount_at.get(a + offset)
                if old_index is None:
                    continue
                new_index = new.amount_at[b + offset]
                if old_index in old.cut_off or new_index in new.cut_off:
                    continue
                if _replaces(old.quantities[old_index], new.quantities[new_index]):
                    found.append((i, j, old_index, new_index))
    return found


def _candidates(
    timelines: dict[str, list[tuple[_Document, Interval]]],
) -> dict[str, list[_Candidate]]:
    """The replaced amounts per article; long corpora are paired in worker processes."""
    inputs = [[(d.body, d.quantities) for d, _ in line] for line in timelines.values()]
    if len(inputs) < _PARALLEL_FROM:
        results = list(map(_replacements, inputs))
    else:
        with ProcessPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_replacements, inputs, chunksize=8))
    candidates: dict[str, list[_Candidate]] = {}
    for (cid, line), pairs in zip(timelines.items(), results, strict=True):
        if not pairs:
            continue
        candidates[cid] = [
            _Candidate(
                line[i][0],
                line[j][0],
                old_index,
                new_index,
                line[i][1].valid_from,
                line[i][1].valid_to,
                line[j][1].valid_from,
                line[j][1].valid_to,
                adjacent=j == i + 1,
            )
            for i, j, old_index, new_index in pairs
        ]
    return candidates


_CLAUSE_END = {".", ";", ":", ",", "|", _MASK}


def _clauses(tokens: tuple[str, ...]) -> tuple[list[tuple[str, ...]], list[int]]:
    """The tokens cut after punctuation and amounts, and where each piece starts."""
    ends = [i + 1 for i, token in enumerate(tokens) if token in _CLAUSE_END]
    starts = [0, *(end for end in ends if end < len(tokens))]
    pieces = [tokens[i:j] for i, j in zip(starts, [*starts[1:], len(tokens)], strict=True)]
    return pieces, [*starts, len(tokens)]


def _matching_blocks(old: tuple[str, ...], new: tuple[str, ...]) -> list[tuple[int, int, int]]:
    """`(old start, new start, length)` of the runs of tokens that both versions keep.

    SequenceMatcher slows down with the square of the length, and long articles repeat the
    same words and amounts. So whole clauses are matched first, and tokens are compared only
    where clauses differ.
    """
    old_pieces, old_at = _clauses(old)
    new_pieces, new_at = _clauses(new)
    blocks: list[tuple[int, int, int]] = []

    def keep(a: int, b: int, size: int) -> None:
        if size == 0:
            return
        if blocks:
            last_a, last_b, last_size = blocks[-1]
            if (last_a + last_size, last_b + last_size) == (a, b):
                blocks[-1] = (last_a, last_b, last_size + size)
                return
        blocks.append((a, b, size))

    clauses = SequenceMatcher(None, old_pieces, new_pieces, autojunk=False)
    for tag, i1, i2, j1, j2 in clauses.get_opcodes():
        a, b = old_at[i1], new_at[j1]
        if tag == "equal":
            keep(a, b, old_at[i2] - a)
        elif tag == "replace":
            words = SequenceMatcher(None, old[a : old_at[i2]], new[b : new_at[j2]], autojunk=False)
            for block in words.get_matching_blocks():
                keep(a + block.a, b + block.b, block.size)
    return blocks


# Filters


def _is_unique(candidate: _Candidate) -> bool:
    old = candidate.old.quantities[candidate.old_index]
    new = candidate.new.quantities[candidate.new_index]
    return (
        candidate.old.count(old) == 1
        and candidate.new.count(old) == 0
        and candidate.new.count(new) == 1
        and candidate.old.count(new) == 0
    )


_MONTH_NAMES = (
    "janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre"
)
_ORDINAL = re.compile(
    rf"\b(premiers?|premières?|1er|1re|secondes?|seconds?|\w+ièmes?)\b(?! (?:{_MONTH_NAMES})\b)",
    re.IGNORECASE,
)
_LIST_NUMBER = re.compile(
    r"\(*\s*(\d{1,3}|[IVX]+|[A-Za-z])(?: ?(bis|ter|quater|quinquies))? ?(?:°|º|o\b|\)|\.)"
)


def _ordinals(sentence: str) -> tuple[list[str], tuple[str | None, ...]]:
    """The ordinal words of a sentence and the list number it starts with."""
    words: list[str] = []
    for match in _ORDINAL.finditer(sentence):
        word = match[1].lower().removesuffix("s")
        if word in ("premier", "première", "1er", "1re"):
            word = "1"
        elif word in ("second", "seconde", "deuxième"):
            word = "2"
        words.append(word)
    number = _LIST_NUMBER.match(sentence)
    return sorted(words), number.groups() if number else ()


def _same_ordinals(candidate: _Candidate) -> bool:
    """Amounts of "la première part" and "la seconde part" are two rules, not one that changed."""
    old, new = (document.passage(index).span for document, index, *_ in candidate.sides())
    return _ordinals(old) == _ordinals(new)


_MONTH = r"(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)"
_DAY_MONTH = rf"(?:\d{{1,2}} ?er|\d{{1,2}}) {_MONTH}"
_YEAR = r"(?:19|20)\d\d"
_LIMITING_NOTA = re.compile(
    r"s'appliqu|applicable|[àa] compter|[àa] partir|\bouverts?\b|\bclos\b|jusqu'au"
    r"|entr(?:e|ent|era|eront) en (?:vigueur|application)|entrée en vigueur"
    r"|prend\w* effet|prennent effet|abrog|par dérogation|[àa] titre transitoire"
    r"|\b(?:voir|se reporter)\b[^.]{0,120}\b(?:loi|ordonnance)\b"
    r"|\bloi\b.{0,100}\b(?:conditions|dispositions|modalités) d'application"
    rf"|\b(?:avant|après|entre)\b[^.]{{0,30}}?\b(?:{_DAY_MONTH}|{_YEAR})"
    rf"|\bau titre d[^.]{{0,60}}?\b{_YEAR}\b",
    re.IGNORECASE,
)


@cache
def _nota_limits(nota: str) -> bool:
    return _LIMITING_NOTA.search(normalise(nota)) is not None


_WHOLE_ARTICLE = re.compile(
    r"\b(?:le présent article|du présent article|au présent article|cet article"
    r"|les présentes dispositions)\b",
    re.IGNORECASE,
)
_TAKES_EFFECT = re.compile(
    r"s'appliqu|\bapplicables?\b|entrent? en vigueur|prend\w* effet|prennent effet", re.IGNORECASE
)
_DATED = re.compile(rf"[àa] compter|[àa] partir|jusqu'au|{_DAY_MONTH}|\b{_YEAR}\b", re.IGNORECASE)


def _body_limits(document: _Document) -> bool:
    return any(
        _WHOLE_ARTICLE.search(sentence)
        and _TAKES_EFFECT.search(sentence)
        and _DATED.search(sentence)
        for line in document.lines
        for start, end in _sentences(document.body, line)
        for sentence in (document.body[start:end],)
    )


_LAW_TITLE = re.compile(
    r"\b(?:loi|décret|ordonnance|arrêté|règlement|directive)s?\b"
    r"(?:\s+(?:organique|\((?:CE|UE|CEE|Euratom)\)))*"
    r"(?:\s+(?:n[°o]\s*)?\d[\w./-]*)?"
    r"(?:\s+du (?:Conseil|Parlement européen et du Conseil|Parlement et du Conseil|la Commission))?"
    rf"(?:\s+du\s+{_DAY_MONTH}\s+\d{{4}})?"
    r"(?:\s+de finances(?:\s+rectificative)?\s+pour\s+\d{4})?",
    re.IGNORECASE,
)
_ARTICLE_ITEM = (
    r"(?:[LRDA]\.?\s*)?\*?\d+(?:[.-]\d+)*"
    r"(?:\s+(?:(?:bis|ter|quater|quinquies|sexies|septies|octies|nonies|[a-z]*(?:decies|vicies))\b"
    r"|[A-Z]{1,3}\b))*"
)
_ARTICLE_REFERENCE = re.compile(
    rf"\b(?:[Aa]rticles?|[Aa]rt\.)\s+{_ARTICLE_ITEM}(?:\s*(?:,|et\b|ou\b|à\b)\s*{_ARTICLE_ITEM}"
    rf"(?!\s+{_MONTH}))*"
)
_BARE_YEAR = re.compile(
    r"(?<![\w.,/-])(?:1[89]|20)\d\d(?![\w/-]|[.,]\d)"
    r"(?!\s+(?:habitants|hectares|mètres|hectolitres|kilogrammes|tonnes|kilomètres|litres))"
)
_DATE_INTRODUCED = re.compile(
    r"\b(?:[àa] compter|[àa] partir|jusqu'(?:au|à)|avant|après|depuis|entre|au titre d(?:e|u|es)\b"
    r"|ouverte?s?|clos(?:e|es)?|antérieure?(?:e?s|ment)?|postérieure?(?:e?s|ment)?|conclue?s?"
    r"|au plus tard)"
    rf"[^.;:]{{0,40}}?\b(?:{_DAY_MONTH}|{_YEAR})\b"
    r"|\b\d{1,2}[/.]\d{1,2}[/.](?:19|20)\d\d\b",
    re.IGNORECASE,
)


@cache
def _has_date_condition(passage: str) -> bool:
    amounts_masked = _masked(passage)
    text = _ARTICLE_REFERENCE.sub(" ", _LAW_TITLE.sub(" ", amounts_masked))
    return bool(_BARE_YEAR.search(text) or _DATE_INTRODUCED.search(text))


def _masked(text: str) -> str:
    pieces: list[str] = []
    cursor = 0
    for quantity in find_quantities(text):
        pieces += [text[cursor : quantity.start], _MASK]
        cursor = quantity.end
    return "".join([*pieces, text[cursor:]])


def _words(text: str) -> list[str]:
    return re.findall(rf"\w+|{_MASK}", _masked(text).lower())


def _usable_length(passage: str) -> bool:
    words = sum(word != _MASK for word in _words(passage))
    return words >= _MIN_WORDS and len(passage) <= _MAX_CHARS


def _shingles(text: str) -> frozenset[tuple[str, ...]]:
    words = _words(text)
    return frozenset(
        tuple(words[i : i + _SHINGLE]) for i in range(max(1, len(words) - _SHINGLE + 1))
    )


class _PassageIndex:
    """Every passage with an amount, searchable for near copies under another article."""

    def __init__(self, documents: Iterable[tuple[_Document, list[Interval]]]) -> None:
        owners: defaultdict[str, list[Interval]] = defaultdict(list)
        for document, intervals in documents:
            for text in {document.passage(n).text for n in range(len(document.quantities))}:
                owners[text] += intervals
        self._shingles = [_shingles(text) for text in owners]
        self._owners = list(owners.values())
        self._postings: defaultdict[tuple[str, ...], list[int]] = defaultdict(list)
        for number, shingles in enumerate(self._shingles):
            for shingle in shingles:
                self._postings[shingle].append(number)

    def has_twin(self, cid: str, passage: str, start: date, end: date | None) -> bool:
        wanted = _shingles(passage)
        last = min(end or FREEZE + timedelta(days=1), FREEZE + timedelta(days=1))
        # A twin shares at least 60% of these shingles, so it shares one of any 40% plus one:
        # looking up only the rarest keeps common wording from matching everything.
        needed = math.ceil(_JACCARD * len(wanted))
        rarest = sorted(wanted, key=lambda s: (len(self._postings.get(s, ())), s))
        checked: set[int] = set()
        for shingle in rarest[: len(wanted) - needed + 1]:
            for number in self._postings.get(shingle, ()):
                if number in checked:
                    continue
                checked.add(number)
                other = self._shingles[number]
                shared = len(wanted & other)
                if shared >= _JACCARD * (len(wanted) + len(other) - shared) and any(
                    i.cid != cid
                    and i.valid_from < last
                    and (i.valid_to is None or start < i.valid_to)
                    for i in self._owners[number]
                ):
                    return True
        return False


# Report


def report(screening: Screening) -> dict[str, object]:
    changes = screening.changes
    eligible = {c.cid for c in changes}

    def counts(label: Callable[[Change], str]) -> dict[str, dict[str, int]]:
        found: defaultdict[str, list[str]] = defaultdict(list)
        for change in changes:
            found[label(change)].append(change.cid)
        return {
            key: {"articles": len(set(cids)), "changes": len(cids)}
            for key, cids in sorted(found.items())
        }

    return {
        "freeze": FREEZE.isoformat(),
        "exclusion_table": [step.model_dump() for step in screening.table],
        "eligible_articles": len(eligible),
        "eligible_changes": len(changes),
        "replaced_amount_not_eligible_articles": len(screening.replaced_cids - eligible),
        "by_code": counts(lambda c: CODE_NAMES.get(c.code_id, c.code_id)),
        "by_unit": counts(
            lambda c: c.old.unit.value if c.kind == "same_unit" else f"{c.old.unit} to {c.new.unit}"
        ),
        "by_kind": counts(lambda c: c.kind),
        "by_decade": counts(lambda c: f"{c.new.valid_from.year // 10 * 10}s"),
    }


def sample_text(changes: Sequence[Change], size: int = 40) -> str:
    """A fixed random sample to be read by a person: one change each of distinct articles."""
    articles: defaultdict[str, list[Change]] = defaultdict(list)
    for change in changes:
        articles[change.cid].append(change)
    generator = random.Random(0)
    drawn = generator.sample(list(articles.values()), min(size, len(articles)))
    chosen = [generator.choice(found) for found in drawn]
    blocks: list[str] = []
    for number, change in enumerate(chosen, start=1):
        lines = [
            f"## {number}. {CODE_NAMES.get(change.code_id, change.code_id)} art. {change.num} "
            f"({change.cid}) {change.kind}, {'adjacent' if change.adjacent else 'not adjacent'}"
        ]
        for name, side in (("old", change.old), ("new", change.new)):
            lines += [
                f"{name}: {side.value} {side.unit} | {side.valid_from} to {side.valid_to}"
                f" | {side.version_id}",
                f"  context: {side.context}",
                f"  span: {side.span}",
            ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def main() -> None:
    screening = screen(load_versions(Settings.load().data_dir))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/eligibility.json").write_text(
        json.dumps(report(screening), ensure_ascii=False, indent=2) + "\n"
    )
    sample = Path(".plan/reports/task-05-sample.txt")
    if sample.parent.is_dir():
        sample.write_text(sample_text(screening.changes))
    for step in screening.table:
        print(f"{step.name:36} {step.before:6} -{step.removed:<6} {step.after:6}")


if __name__ == "__main__":
    main()

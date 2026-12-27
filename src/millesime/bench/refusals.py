"""Refusal cases whose gold needs no judgement.

(a) a named article on a date when it did not exist yet or had been repealed, (b) a question
outside the declared corpus, (c) a named article on a date before its first version. Every
claim of absence is checked here against all versions, by number and by text.
"""

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from millesime.article_text import article_text
from millesime.bench.date_phrases import pick
from millesime.bench.eligibility import FREEZE, WINDOW_START
from millesime.bench.splits import SplitRow, apportion
from millesime.data.corpus import RawVersion
from millesime.store.intervals import Interval, resolve_intervals

OUTSIDE_TOPICS = tuple(
    (Path(__file__).parent / "prompts" / "outside_topics.txt").read_text("utf-8").splitlines()
)

# Dates keep this far from the edges of a gap, as the drawn dates of answerable cases do.
_MARGIN = timedelta(days=15)
# How far before the first version a date of kind (c) may lie.
_BEFORE_FIRST_DAYS = 5 * 365
_SHINGLE = 5
_LIVES_ON = 0.5
_SPLITS = ("dev", "calibration", "test")


class RefusalDraw(BaseModel, frozen=True):
    kind: Literal["a", "c"]
    on: date


class OutsideCase(BaseModel, frozen=True):
    rank: int
    topic: str
    on: date


def _key(code_id: str, num: str) -> tuple[str, str]:
    return code_id, "".join(num.split()).lower()


def _shingles(text: str) -> frozenset[int]:
    words = re.findall(r"\w+", text.lower())
    size = min(_SHINGLE, len(words))
    return frozenset(hash(tuple(words[i : i + size])) for i in range(len(words) - size + 1) if size)


class ArticleIndex:
    """Versions looked up by article number, which is what a question names."""

    def __init__(self, versions: Sequence[RawVersion]) -> None:
        self._versions = {v.version_id: v for v in versions}
        self._intervals = resolve_intervals(versions)
        self._by_number: defaultdict[tuple[str, str], list[Interval]] = defaultdict(list)
        for interval in self._intervals:
            version = self._versions[interval.version_id]
            self._by_number[_key(version.code_id, version.num)].append(interval)
        self._shingled: dict[str, frozenset[int]] = {}

    def intervals(self, code_id: str, num: str) -> list[Interval]:
        """Every period during which some article carried this number, by start."""
        return sorted(
            self._by_number.get(_key(code_id, num), []), key=lambda i: (i.valid_from, i.cid)
        )

    def version(self, version_id: str) -> RawVersion:
        return self._versions[version_id]

    def in_force(self, code_id: str, num: str, on: date) -> bool:
        return any(_covers(interval, on) for interval in self.intervals(code_id, num))

    def lives_on(self, code_id: str, num: str, on: date) -> bool:
        """True when half of some version of this article is found in a text in force that day."""
        own = [self._shingles_of(i.version_id) for i in self.intervals(code_id, num)]
        own = [shingles for shingles in own if shingles]
        for interval in self._intervals:
            if not _covers(interval, on):
                continue
            other = self._shingles_of(interval.version_id)
            if any(len(mine & other) >= _LIVES_ON * len(mine) for mine in own):
                return True
        return False

    def _shingles_of(self, version_id: str) -> frozenset[int]:
        if version_id not in self._shingled:
            version = self._versions[version_id]
            self._shingled[version_id] = _shingles(article_text(version.html, version.text))
        return self._shingled[version_id]


def _covers(interval: Interval, on: date) -> bool:
    return interval.valid_from <= on and (interval.valid_to is None or on < interval.valid_to)


def _outside_life(intervals: Sequence[Interval]) -> list[tuple[date, date]]:
    """First and last day, margins taken off, of the window before and after the article's life.

    A hole between two versions is left out: it shows that the corpus lacks a version, not
    that the article was repealed.
    """
    if not intervals:
        return []
    spans: list[tuple[date, date]] = []
    first = intervals[0].valid_from
    if first > WINDOW_START:
        spans.append((WINDOW_START, min(first - timedelta(days=1), FREEZE)))
    end = max(interval.valid_to or date.max for interval in intervals)
    if end <= FREEZE:
        spans.append((max(end, WINDOW_START), FREEZE))
    usable = [(start + _MARGIN, last - _MARGIN) for start, last in spans]
    return [(start, last) for start, last in usable if start <= last]


def _day_in(first: date, last: date, seed: str, label: str) -> date:
    return first + timedelta(days=pick(seed, label, (last - first).days + 1))


def _draw_a(index: ArticleIndex, row: SplitRow, seed: str) -> date | None:
    """A date outside the article's life, taken only if its text is gone too."""
    gaps = _outside_life(index.intervals(row.code_id, row.num))
    if not gaps:
        return None
    start = pick(seed, f"gap:{row.cid}", len(gaps))
    for first, last in gaps[start:] + gaps[:start]:
        on = _day_in(first, last, seed, f"refusal_a:{row.cid}")
        if not index.lives_on(row.code_id, row.num, on):
            return on
    return None


def _draw_c(index: ArticleIndex, row: SplitRow, seed: str) -> date | None:
    intervals = index.intervals(row.code_id, row.num)
    if not intervals or intervals[0].valid_from > WINDOW_START:
        return None
    last = intervals[0].valid_from - _MARGIN
    return _day_in(last - timedelta(days=_BEFORE_FIRST_DAYS), last, seed, f"refusal_c:{row.cid}")


def plan_refusals(
    rows: Sequence[SplitRow], index: ArticleIndex, seed: str
) -> dict[str, RefusalDraw]:
    """Kind and date for each row that can serve, keeping the two kinds level in rank order.

    A row drawn for one kind (`refusal_kind`) serves that kind only. A row without one takes
    the kind that has fewer so far. Rows that cannot serve are left out.
    """
    counts = {"a": 0, "c": 0}
    draws: dict[str, RefusalDraw] = {}
    for row in sorted(rows, key=lambda r: r.rank):
        early = None if row.refusal_kind == "a" else _draw_c(index, row, seed)
        # The text comparison is the costly part, so it is skipped when (c) is due anyway.
        if early is not None and counts["c"] < counts["a"]:
            draw = RefusalDraw(kind="c", on=early)
        elif row.refusal_kind != "c" and (late := _draw_a(index, row, seed)) is not None:
            draw = RefusalDraw(kind="a", on=late)
        elif early is not None:
            draw = RefusalDraw(kind="c", on=early)
        else:
            continue
        counts[draw.kind] += 1
        draws[row.cid] = draw
    return draws


def outside_cases(split: str, weights: Mapping[str, int], seed: str) -> list[OutsideCase]:
    """This split's share of the topics, in rank order. No topic serves two splits."""
    shuffled = sorted(OUTSIDE_TOPICS, key=lambda topic: pick(seed, f"topic:{topic}", 2**64))
    sizes = apportion(len(shuffled), [weights[name] for name in _SPLITS])
    start = sum(sizes[: _SPLITS.index(split)])
    first = WINDOW_START + _MARGIN
    return [
        OutsideCase(rank=rank, topic=topic, on=_day_in(first, FREEZE, seed, f"outside:{topic}"))
        for rank, topic in enumerate(shuffled[start : start + sizes[_SPLITS.index(split)]], 1)
    ]

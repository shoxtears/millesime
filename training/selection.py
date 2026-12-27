"""Which chunks get a question, and which passages stand against them as hard negatives.

Every choice is a hash of the protocol commit and of what is chosen, so the same corpus always
gives the same data.
"""

import hashlib
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache
from typing import Literal

from millesime.bench.eligibility import FREEZE, WINDOW_START
from millesime.quantities import find_quantities
from training.nearcopy import NEAR_COPY, NearIndex, share, shingles
from training.passages import Passage

_MIN_CHARS = 200
_HELD_OUT_ONE_IN = 10
_BM25_POOL = 20
_CONDITION = re.compile(
    r"(?i)\b(?:si|lorsqu\w+|lorsqu['\u2019]|à condition|sous réserve|à défaut|sauf)\b"
)
_LIST_ITEM = re.compile(r"(?m)^\s*(?:\d+\s*[°.)]|[a-z]\)|[-\u2013\u2014])")

Search = Callable[[str, date], Sequence[str]]
"""The hashes of the chunks a lexical search finds for a question among the law of a date."""


@dataclass(frozen=True, slots=True)
class Negative:
    cid: str
    hash: str
    text: str
    kind: Literal["chapter", "bm25"]


@dataclass(frozen=True, slots=True)
class Choice:
    passage: Passage
    heldout: bool
    date: date
    """A day on which the passage applies."""


@dataclass
class _Tally:
    """Asks for a chunk without an amount as long as at most a third of those chosen have none."""

    total: int = 0
    plain: int = 0

    def add(self, passage: Passage) -> None:
        self.total += 1
        self.plain += not has_amount(passage.body)

    def want_plain(self, also: Passage | None = None) -> bool:
        """`also` is chosen but not yet counted."""
        total = self.total + (also is not None)
        plain = self.plain + (also is not None and not has_amount(also.body))
        return 3 * plain <= total


class Seeds:
    def __init__(self, commit: str) -> None:
        self._commit = commit

    def hash(self, purpose: str, *parts: str) -> str:
        seed = hashlib.sha256(f"{self._commit}:training:{purpose}".encode()).hexdigest()
        return hashlib.sha256(":".join((seed, *parts)).encode()).hexdigest()

    def day(self, purpose: str, first: date, last: date, *parts: str) -> date:
        offset = int(self.hash(purpose, *parts), 16) % ((last - first).days + 1)
        return first + timedelta(days=offset)


class Material:
    """The passages training may use: those of training articles that copy no closed text.

    The articles held out for the checkpoint choice are kept apart, and whatever of the rest
    repeats one of them is left out of the training part.
    """

    def __init__(
        self, passages: Sequence[Passage], splits: Mapping[str, str], seeds: Seeds
    ) -> None:
        self.seeds = seeds
        ordered = sorted(passages, key=lambda p: (p.cid, p.version_id, p.hash))
        train = {cid for cid, split in splits.items() if split == "train"}
        closed = [p for p in ordered if splits.get(p.cid, "train") != "train"]
        closed_hashes = {p.hash for p in closed}
        closed_texts = NearIndex((p.cid, p.body) for p in closed)
        own = [p for p in ordered if p.cid in train and p.hash not in closed_hashes]
        copies = {p.hash for p in own if closed_texts.holds(p.body)}
        self.allowed = [p for p in own if p.hash not in copies]
        """Held out or not."""
        self.heldout = {
            p.cid
            for p in self.allowed
            if int(seeds.hash("heldout", p.cid), 16) % _HELD_OUT_ONE_IN == 0
        }
        held_texts = NearIndex((p.cid, p.body) for p in self.allowed if p.cid in self.heldout)
        rest = [p for p in self.allowed if p.cid not in self.heldout]
        repeats = {p.hash for p in rest if held_texts.holds(p.body)}
        self.training = [p for p in rest if p.hash not in repeats]
        self.eval_date = seeds.day("eval_date", WINDOW_START, FREEZE)
        """The day whose law the held-out questions are searched in."""

    def choose(self, pairs: int) -> list[Choice]:
        """Up to `pairs` chunks in the order of the seed, a shorter list being its beginning."""
        by_article: defaultdict[str, list[Passage]] = defaultdict(list)
        for passage in [*self.training, *(p for p in self.allowed if p.cid in self.heldout)]:
            if len(passage.body) >= _MIN_CHARS:
                by_article[passage.cid].append(passage)
        order = sorted(by_article, key=lambda cid: self.seeds.hash("order", cid))

        held: dict[str, Choice] = {}
        tally = _Tally()
        for cid in order:
            if cid in self.heldout:
                current = [p for p in by_article[cid] if p.in_force(self.eval_date)]
                if current:
                    first = self._ranked(current, plain=tally.want_plain())[0]
                    tally.add(first)
                    held[cid] = Choice(first, True, self.eval_date)

        wanted = pairs - len(held)
        tally, trained = _Tally(), 0
        chosen: list[Choice] = []
        for cid in order:
            if cid in held:
                chosen.append(held[cid])
            if cid in self.heldout or trained >= wanted:
                continue
            for passage in self._one_or_two(by_article[cid], tally)[: wanted - trained]:
                tally.add(passage)
                trained += 1
                chosen.append(Choice(passage, False, self._day(passage)))
        return chosen

    def _one_or_two(self, passages: list[Passage], before: "_Tally") -> list[Passage]:
        first = self._ranked(passages, plain=before.want_plain())[0]
        text = shingles(first.body)
        others = [
            p
            for p in passages
            if p.version_id != first.version_id
            and p.hash != first.hash
            and share(text, shingles(p.body)) < NEAR_COPY
        ]
        if not others:
            return [first]
        plain = before.want_plain(first)
        return [first, self._ranked(others, plain=plain)[0]]

    def _ranked(self, passages: list[Passage], *, plain: bool) -> list[Passage]:
        def key(passage: Passage) -> tuple[bool, bool, str]:
            amount = has_amount(passage.body)
            # An amount first, then a condition or a list; where none is wanted, no amount first.
            wrong_amount = amount == plain
            plain_prose = not _structured(passage.body)
            return (
                wrong_amount,
                plain_prose,
                self.seeds.hash("chunk", passage.hash, passage.version_id),
            )

        return sorted(passages, key=key)

    def _day(self, passage: Passage) -> date:
        last = FREEZE
        if passage.valid_to is not None:
            last = min(passage.valid_to - timedelta(days=1), FREEZE)
        first = max(passage.valid_from, WINDOW_START)
        return self.seeds.day("date", min(first, last), last, passage.hash, passage.version_id)


class Negatives:
    """One passage of the same chapter and one that BM25 finds, both of other training articles."""

    def __init__(self, material: Material, search: Search) -> None:
        self._seeds = material.seeds
        self._search = search
        self._by_hash: defaultdict[str, list[Passage]] = defaultdict(list)
        self._by_chapter: defaultdict[tuple[str, str], list[Passage]] = defaultdict(list)
        for passage in material.training:
            if len(passage.body) >= _MIN_CHARS:
                self._by_hash[passage.hash].append(passage)
                self._by_chapter[_chapter(passage)].append(passage)

    def of(self, choice: Choice, question: str) -> list[Negative]:
        positive = choice.passage
        text = shingles(positive.body)
        taken = {positive.cid}
        negatives: list[Negative] = []

        def rank(passage: Passage) -> str:
            return self._seeds.hash("negative", positive.hash, passage.hash, passage.cid)

        def take(kind: Literal["chapter", "bm25"], candidates: list[Passage]) -> None:
            for passage in sorted(candidates, key=rank):
                if passage.cid in taken or not passage.in_force(choice.date):
                    continue
                if share(text, shingles(passage.body)) >= NEAR_COPY:
                    continue
                taken.add(passage.cid)
                negatives.append(Negative(passage.cid, passage.hash, passage.content, kind))
                return

        take("chapter", self._by_chapter[_chapter(positive)])
        found: list[Passage] = []
        for digest in self._search(question, choice.date):
            current = [
                p
                for p in self._by_hash.get(digest, [])
                if p.cid not in taken and p.in_force(choice.date)
            ]
            if current and share(text, shingles(current[0].body)) < NEAR_COPY:
                found.append(current[0])
            if len(found) == _BM25_POOL:
                break
        take("bm25", found)
        return negatives


@cache
def has_amount(text: str) -> bool:
    return bool(find_quantities(text))


def _structured(text: str) -> bool:
    """A condition or a list."""
    return bool(_CONDITION.search(text) or _LIST_ITEM.search(text))


def _chapter(passage: Passage) -> tuple[str, str]:
    """The section path down to its chapter; the whole path where no level is a chapter."""
    levels = passage.section_path.split(" > ")
    for depth in range(len(levels), 0, -1):
        if levels[depth - 1].lstrip().lower().startswith("chapitre"):
            return passage.code_id, " > ".join(levels[:depth])
    return passage.code_id, passage.section_path

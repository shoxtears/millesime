"""Choose the material of the challenge cases: `python -m millesime.challenge.select`.

Articles come from the training part of the split table that training did not use. A program
finds passages that match the pattern of a kind, and a seed draws three times what is needed.
Prints counts only.
"""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from datetime import date, timedelta
from functools import cached_property
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from training.nearcopy import NEAR_COPY, shingles

from millesime.article_text import article_text
from millesime.bench.eligibility import FREEZE, Change, Side, screen
from millesime.challenge import patterns
from millesime.challenge.patterns import Stretch
from millesime.config import Settings
from millesime.data.corpus import CODE_NAMES, RawVersion, load_versions
from millesime.quantities import Unit, find_quantities, parse_quantity, same_quantity
from millesime.store.intervals import Interval, resolve_intervals

SEED = "millesime:challenge:1"
FIRST_DAY = date(2000, 1, 1)
SPLITS_PATH = Path("data/splits/articles.csv")

Kind = Literal["boundary", "transitional", "two_articles", "exception", "false_premise"]
KINDS: tuple[Kind, ...] = (
    "boundary",
    "transitional",
    "two_articles",
    "exception",
    "false_premise",
)
Part = Literal["dev", "eval"]
QUOTAS: Mapping[Part, int] = {"dev": 4, "eval": 8}
"""Cases of each kind."""
_OVERSAMPLE = 3
# As `bench.validate` has it: with half its sequences elsewhere, a repealed text lives on.
_LIVES_ON = 0.5
# Shorter texts would make boilerplate a copy of everything.
_SMALLEST_TEXT = 10
# Two versions of one rule read alike around the amount that changed.
_SAME_RULE = 0.4


class Passage(BaseModel, frozen=True):
    """What the writer reads of one version. `text` is a verbatim part of its canonical text."""

    cid: str
    num: str
    code: str
    version_id: str
    valid_from: date
    valid_to: date | None
    """The first day the version no longer applies."""
    match: str
    """The sentences the pattern found."""
    text: str


class Candidate(BaseModel, frozen=True):
    kind: Kind
    cid: str
    date: date
    passages: tuple[Passage, ...]
    target: str = ""
    """The version the gold must come from, where the program decides it."""
    hint: str = ""
    """What the pattern saw: an application date, a wrong amount, a repeal."""
    wrong_value: str = ""
    wrong_unit: str = ""
    repealed: bool = False
    part: Part = "eval"
    rank: int = 0
    """Part and rank are given by the draw; until then a candidate is only a proposal."""


def seeded(*parts: str) -> str:
    return hashlib.sha256(":".join((SEED, *parts)).encode()).hexdigest()


def seeded_day(first: date, last: date, *parts: str) -> date:
    return first + timedelta(days=int(seeded(*parts), 16) % ((last - first).days + 1))


def _span(valid_from: date, valid_to: date | None) -> tuple[date, date] | None:
    """The first and last day of a version that a question may name."""
    first = max(valid_from, FIRST_DAY)
    last = min(valid_to - timedelta(days=1), FREEZE) if valid_to else FREEZE
    return (first, last) if first <= last else None


class Corpus:
    def __init__(self, versions: Sequence[RawVersion]) -> None:
        self.versions = {v.version_id: v for v in versions}
        self.timelines: defaultdict[str, list[Interval]] = defaultdict(list)
        for interval in resolve_intervals(versions):
            if interval.valid_from <= FREEZE:
                self.timelines[interval.cid].append(interval)
        self._texts: dict[str, str] = {}

    def text(self, version_id: str) -> str:
        if version_id not in self._texts:
            version = self.versions[version_id]
            self._texts[version_id] = article_text(version.html, version.text)
        return self._texts[version_id]

    def latest(self, cid: str) -> RawVersion:
        return self.versions[self.timelines[cid][-1].version_id]

    @cached_property
    def numbers(self) -> dict[tuple[str, str], list[str]]:
        """Articles by code and number."""
        found: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
        for cid, line in self.timelines.items():
            for interval in line:
                version = self.versions[interval.version_id]
                key = (CODE_NAMES.get(version.code_id, ""), version.num.replace("*", ""))
                found[key].add(cid)
        return {key: sorted(cids) for key, cids in found.items()}

    def on(self, cid: str, day: date) -> Interval | None:
        return next(
            (
                i
                for i in self.timelines.get(cid, [])
                if i.valid_from <= day and (i.valid_to is None or day < i.valid_to)
            ),
            None,
        )

    def passage(
        self, cid: str, version_id: str, valid: tuple[date, date | None], at: Stretch
    ) -> Passage:
        version, text = self.versions[version_id], self.text(version_id)
        return Passage(
            cid=cid,
            num=version.num,
            code=CODE_NAMES.get(version.code_id, version.code_id),
            version_id=version_id,
            valid_from=valid[0],
            valid_to=valid[1],
            match=text[at.start : at.end],
            text=patterns.window(version, text, at),
        )


# The pool


class _Negative(BaseModel, frozen=True):
    cid: str


class _Pair(BaseModel, frozen=True):
    """The ids of a training pair; its texts are not read."""

    cid: str
    negatives: tuple[_Negative, ...] = ()


def used_in_training(path: Path) -> set[str]:
    """Positives, negatives and the held-out articles, which have pairs without negatives."""
    used: set[str] = set()
    for line in path.read_bytes().split(b"\n"):
        if line:
            pair = _Pair.model_validate_json(line)
            used |= {pair.cid, *(n.cid for n in pair.negatives)}
    return used


def read_splits(path: Path = SPLITS_PATH) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as file:
        return {row["cid"]: row["split"] for row in csv.DictReader(file)}


def pool_of(corpus: Corpus, splits: Mapping[str, str], used: Collection[str]) -> set[str]:
    return {
        cid
        for cid, split in splits.items()
        if split == "train"
        and cid not in used
        and any(_span(i.valid_from, i.valid_to) for i in corpus.timelines.get(cid, []))
    }


# The patterns


def _versions_of(corpus: Corpus, cid: str) -> list[tuple[Interval, tuple[date, date]]]:
    """The intervals of an article that reach into the window, with the days inside it."""
    return [(i, days) for i in corpus.timelines[cid] if (days := _span(i.valid_from, i.valid_to))]


def transitional(corpus: Corpus, cid: str, dropped: Counter[str]) -> Candidate | None:
    found: list[Candidate] = []
    for interval, (first, last) in _versions_of(corpus, cid):
        version, text = corpus.versions[interval.version_id], corpus.text(interval.version_id)
        cut = patterns.sentences(version, text)
        for dated in patterns.application_dates(text, cut, interval.valid_from):
            valid = (interval.valid_from, interval.valid_to)
            passage = corpus.passage(cid, interval.version_id, valid, dated.at)
            who = "population" if dated.population else "application"
            found.append(
                Candidate(
                    kind="transitional",
                    cid=cid,
                    date=seeded_day(first, last, "date", "transitional", interval.version_id),
                    passages=(passage,),
                    hint=f"{who} date {dated.day}, version from {interval.valid_from}",
                )
            )
    return _one(found)


def exception(corpus: Corpus, cid: str, dropped: Counter[str]) -> Candidate | None:
    found: list[Candidate] = []
    for interval, (first, last) in _versions_of(corpus, cid):
        version, text = corpus.versions[interval.version_id], corpus.text(interval.version_id)
        for at in patterns.exceptions(text, patterns.sentences(version, text)):
            valid = (interval.valid_from, interval.valid_to)
            day = seeded_day(first, last, "date", "exception", interval.version_id)
            passage = corpus.passage(cid, interval.version_id, valid, at)
            found.append(Candidate(kind="exception", cid=cid, date=day, passages=(passage,)))
    return _one(found)


def two_articles(
    corpus: Corpus, cid: str, pool: Collection[str], dropped: Counter[str]
) -> Candidate | None:
    found: list[Candidate] = []
    seen: Counter[str] = Counter()
    for interval, (first, last) in _versions_of(corpus, cid):
        version, text = corpus.versions[interval.version_id], corpus.text(interval.version_id)
        own = CODE_NAMES.get(version.code_id, "")
        for reference in patterns.references(text, patterns.sentences(version, text)):
            # A bare number in an annex may mean the annex or the code: not told apart here.
            code = reference.code or (own if own in ("CGI", "LPF") else "")
            named = corpus.numbers.get((code, reference.num), [])
            if len(named) != 1 or named[0] == cid:
                seen["reference_unresolved"] += 1
                continue
            day = seeded_day(first, last, "date", "two_articles", interval.version_id)
            other = corpus.on(named[0], day)
            if other is None:
                seen["named_article_not_in_force"] += 1
                continue
            body = corpus.text(other.version_id)
            cut = patterns.sentences(corpus.versions[other.version_id], body)
            holds = next(
                (
                    at
                    for at in cut
                    if any(
                        q.unit in reference.units for q in find_quantities(body[at.start : at.end])
                    )
                ),
                None,
            )
            if holds is None:
                seen["named_article_without_amount"] += 1
                continue
            if named[0] not in pool:
                seen["named_article_not_free"] += 1
                continue
            passages = (
                corpus.passage(
                    cid, interval.version_id, (interval.valid_from, interval.valid_to), reference.at
                ),
                corpus.passage(
                    named[0], other.version_id, (other.valid_from, other.valid_to), holds
                ),
            )
            found.append(Candidate(kind="two_articles", cid=cid, date=day, passages=passages))
    if not found and seen:
        dropped[seen.most_common(1)[0][0]] += 1
    return _one(found)


def _one(found: Sequence[Candidate]) -> Candidate | None:
    """One proposal per article, chosen by the seed."""
    return min(
        found,
        key=lambda p: seeded("pick", p.kind, *(x.version_id for x in p.passages), p.hint),
        default=None,
    )


def changes_of(corpus: Corpus, pool: Collection[str]) -> dict[str, list[Change]]:
    """Replaced amounts of the pool, aligned by the benchmark's own code."""
    signatures: defaultdict[str, set[tuple[str, ...]]] = defaultdict(set)
    for cid in pool:
        for interval in corpus.timelines[cid]:
            amounts = find_quantities(corpus.text(interval.version_id))
            signatures[cid].add(tuple(f"{q.value} {q.unit}" for q in amounts))
    moving = {cid for cid, found in signatures.items() if len(found) > 1}
    versions = [
        v for v in corpus.versions.values() if v.cid in moving and v.cid in corpus.timelines
    ]
    grouped: defaultdict[str, list[Change]] = defaultdict(list)
    for change in screen(versions, fiscal_cids=()).replaced_changes:
        grouped[change.cid].append(change)
    return grouped


def _amount_masked(side: Side) -> str:
    text = f"{side.context} {side.span}"
    for q in reversed(find_quantities(text)):
        text = f"{text[: q.start]}montant{text[q.end :]}"
    return text


def true_change(corpus: Corpus, change: Change) -> str | None:
    """Why an aligned pair of amounts is not one rule with a new amount, or None."""
    if change.kind != "same_unit":
        return "unit_or_currency_changed"
    old, new = shingles(_amount_masked(change.old), 3), shingles(_amount_masked(change.new), 3)
    if len(old & new) < _SAME_RULE * max(len(old), len(new), 1):
        return "passage_rewritten"
    for side, other in ((change.old, change.new), (change.new, change.old)):
        wanted = parse_quantity(side.value, side.unit)
        assert wanted is not None, f"unreadable amount in {side.version_id}"
        if any(same_quantity(wanted, q) for q in find_quantities(corpus.text(other.version_id))):
            return "amount_still_in_other_version"
    return None


def _stated_application(corpus: Corpus, side: Side) -> bool:
    nota = corpus.versions[side.version_id].nota
    return (
        patterns.names_another_day(side.span, side.valid_from)
        or patterns.states_application(side.span)
        or patterns.states_application(nota)
    )


def _side_passage(corpus: Corpus, cid: str, side: Side, valid: tuple[date, date | None]) -> Passage:
    return corpus.passage(cid, side.version_id, valid, Stretch(side.span_start, side.span_end))


def boundary(
    corpus: Corpus, cid: str, changes: Sequence[Change], dropped: Counter[str]
) -> Candidate | None:
    """The last day of the older version or the first of the newer, one half each."""
    found: list[Candidate] = []
    faults: Counter[str] = Counter()
    newer = int(seeded("side", cid), 16) % 2
    for change in changes:
        old, new = change.old, change.new
        if not change.adjacent or old.valid_to != new.valid_from:
            continue
        if not FIRST_DAY < new.valid_from <= FREEZE:
            continue
        if fault := true_change(corpus, change):
            faults[fault] += 1
            continue
        if _stated_application(corpus, new):
            faults["date_of_application_elsewhere"] += 1
            continue
        target = new if newer else old
        day = new.valid_from if newer else new.valid_from - timedelta(days=1)
        passages = (
            _side_passage(corpus, cid, old, (old.valid_from, old.valid_to)),
            _side_passage(corpus, cid, new, (new.valid_from, new.valid_to)),
        )
        hint = f"{'first' if newer else 'last'} day; {old.value} then {new.value} {new.unit}"
        found.append(
            Candidate(
                kind="boundary",
                cid=cid,
                date=day,
                passages=passages,
                target=target.version_id,
                hint=hint,
            )
        )
    if not found and faults:
        dropped[faults.most_common(1)[0][0]] += 1
    return _one(found)


def changed_premise(
    corpus: Corpus, cid: str, changes: Sequence[Change], dropped: Counter[str]
) -> Candidate | None:
    """The question states the amount of another version as the one in force."""
    found: list[Candidate] = []
    faults: Counter[str] = Counter()
    for change in changes:
        old, new = change.old, change.new
        days = _span(new.valid_from, new.valid_to)
        if days is None or old.valid_to is None or old.valid_to > new.valid_from:
            continue
        if fault := true_change(corpus, change):
            faults[fault] += 1
            continue
        passages = (
            _side_passage(corpus, cid, old, (old.valid_from, old.valid_to)),
            _side_passage(corpus, cid, new, (new.valid_from, new.valid_to)),
        )
        found.append(
            Candidate(
                kind="false_premise",
                cid=cid,
                date=seeded_day(*days, "date", "false_premise", new.version_id),
                passages=passages,
                target=new.version_id,
                hint=f"wrong premise {old.value} {old.unit}; in force {new.value}",
                wrong_value=old.value,
                wrong_unit=old.unit.value,
            )
        )
    if not found and faults:
        dropped[faults.most_common(1)[0][0]] += 1
    return _one(found)


def _sum_or_rate(sentence: str) -> bool:
    """A premise rests on a sum or a rate; a period is often only a manner of speaking."""
    units = {q.unit for q in find_quantities(sentence)}
    return bool(units & {Unit.PERCENT, Unit.EUR, Unit.FRF})


def repealed_premise(corpus: Corpus, cid: str) -> Candidate | None:
    """The question relies on an article that had ended by its date."""
    last = corpus.timelines[cid][-1]
    end = last.valid_to
    version = corpus.versions[last.version_id]
    if end is None or not FIRST_DAY <= end <= FREEZE or not version.num:
        return None
    text = corpus.text(last.version_id)
    at = next(
        (s for s in patterns.sentences(version, text) if _sum_or_rate(text[s.start : s.end])),
        None,
    )
    if at is None:
        return None
    day = seeded_day(end, min(end + timedelta(days=730), FREEZE), "date", "repealed", cid)
    named = corpus.numbers.get((CODE_NAMES.get(version.code_id, ""), version.num), [])
    if any(corpus.on(other, day) for other in named):
        return None
    passage = corpus.passage(cid, last.version_id, (last.valid_from, end), at)
    hint = f"article {version.num} ended on {end}"
    return Candidate(
        kind="false_premise",
        cid=cid,
        date=day,
        passages=(passage,),
        hint=hint,
        repealed=True,
    )


def propose(corpus: Corpus, pool: Collection[str], dropped: Counter[str]) -> list[Candidate]:
    changes = changes_of(corpus, pool)
    found: list[Candidate | None] = []
    for cid in sorted(pool):
        of = changes.get(cid, [])
        found += [
            boundary(corpus, cid, of, dropped),
            transitional(corpus, cid, dropped),
            two_articles(corpus, cid, pool, dropped),
            exception(corpus, cid, dropped),
            changed_premise(corpus, cid, of, dropped),
            repealed_premise(corpus, cid),
        ]
    return [p for p in found if p is not None]


# Copies


def near_matches(
    corpus: Corpus, own: Iterable[str], others: Iterable[str], *, share_of_own: float = NEAR_COPY
) -> Iterator[tuple[str, str]]:
    """Pairs of an `own` version and one of `others` that holds a largely equal text.

    The measure of `training.nearcopy`. Only the sequences of `own` are held, so that the far
    larger set of the other side is read one text at a time.
    """
    sizes: dict[str, int] = {}
    held: defaultdict[tuple[str, ...], list[str]] = defaultdict(list)
    for version_id in own:
        found = shingles(corpus.text(version_id))
        sizes[version_id] = len(found)
        for shingle in found:
            held[shingle].append(version_id)
    for other in others:
        theirs = shingles(corpus.text(other))
        shared = Counter(v for s in theirs for v in held.get(s, ()))
        for version_id, count in shared.items():
            if count >= share_of_own * min(sizes[version_id], max(len(theirs), _SMALLEST_TEXT)):
                yield version_id, other


def copies(corpus: Corpus, own: Iterable[str], others: Iterable[str]) -> set[str]:
    """The `own` versions that are near copies of one of `others`."""
    return {version_id for version_id, _ in near_matches(corpus, own, others)}


def lives_on(corpus: Corpus, repealed: Sequence[Candidate]) -> set[str]:
    """The repealed versions of which the text is in another article on the question's date."""
    days: defaultdict[str, list[Candidate]] = defaultdict(list)
    for proposal in repealed:
        days[proposal.passages[0].version_id].append(proposal)
    spans: defaultdict[str, list[Interval]] = defaultdict(list)
    for line in corpus.timelines.values():
        for i in line:
            if i.valid_to is None or i.valid_to > FIRST_DAY:
                spans[i.version_id].append(i)
    return {
        version_id
        for version_id, other in near_matches(corpus, days, spans, share_of_own=_LIVES_ON)
        if any(
            i.cid != p.cid
            and i.valid_from <= p.date
            and (i.valid_to is None or p.date < i.valid_to)
            for p in days[version_id]
            for i in spans[other]
        )
    }


def _all_versions(corpus: Corpus, cids: Iterable[str]) -> list[str]:
    return sorted({i.version_id for cid in cids for i in corpus.timelines.get(cid, [])})


def uncopied(
    corpus: Corpus, proposals: Sequence[Candidate], closed: Collection[str], dropped: Counter[str]
) -> list[Candidate]:
    """Without the proposals that repeat a closed or used article, or a text that lives on."""
    articles = {p.cid for proposal in proposals for p in proposal.passages}
    own = _all_versions(corpus, articles)
    copied = copies(corpus, own, _all_versions(corpus, closed))
    tainted = {corpus.versions[v].cid for v in copied}
    kept: list[Candidate] = []
    for proposal in proposals:
        if any(p.cid in tainted for p in proposal.passages):
            dropped[f"{proposal.kind}: near_copy_of_closed_or_used"] += 1
        else:
            kept.append(proposal)

    moved = lives_on(corpus, [p for p in kept if p.repealed])
    dropped["false_premise: text_lives_on"] += len(moved)
    return [p for p in kept if not (p.repealed and p.passages[0].version_id in moved)]


# The draw


def draw(corpus: Corpus, proposals: Sequence[Candidate], dropped: Counter[str]) -> list[Candidate]:
    """Three times the cases of each kind. An article serves one candidate only, and so does
    a text: a near copy of a drawn one is left out.
    """
    needed = _OVERSAMPLE * sum(QUOTAS.values())
    ranked: dict[Kind, list[Candidate]] = {
        kind: sorted(
            (p for p in proposals if p.kind == kind), key=lambda p: seeded("draw", kind, p.cid)
        )
        for kind in KINDS
    }
    # A third of the false premises rest on a repealed article.
    premises = ranked["false_premise"]
    ranked["false_premise"] = _interleaved(
        [p for p in premises if not p.repealed], [p for p in premises if p.repealed], 2
    )
    taken_articles: set[str] = set()
    taken_versions: list[str] = []
    chosen: list[Candidate] = []
    # The kind with the fewest proposals draws first.
    for kind in sorted(KINDS, key=lambda k: (len(ranked[k]), k)):
        count = 0
        for proposal in ranked[kind]:
            if count == needed:
                break
            articles = {p.cid for p in proposal.passages}
            versions = [p.version_id for p in proposal.passages]
            if articles & taken_articles:
                dropped[f"{kind}: article_already_drawn"] += 1
                continue
            if taken_versions and copies(corpus, versions, taken_versions):
                dropped[f"{kind}: near_copy_of_drawn"] += 1
                continue
            taken_articles |= articles
            taken_versions += versions
            part: Part = "dev" if count % _OVERSAMPLE == 0 else "eval"
            chosen.append(proposal.model_copy(update={"part": part, "rank": count + 1}))
            count += 1
    return sorted(chosen, key=lambda c: (c.rank, KINDS.index(c.kind)))


def _interleaved(
    first: Sequence[Candidate], second: Sequence[Candidate], every: int
) -> list[Candidate]:
    """`every` of the first, one of the second, and what is left of either at the end."""
    result: list[Candidate] = []
    a, b = list(first), list(second)
    while a or b:
        result += a[:every] + b[:1]
        a, b = a[every:], b[1:]
    return result


def select(
    corpus: Corpus, splits: Mapping[str, str], used: Collection[str]
) -> tuple[list[Candidate], Counter[str]]:
    pool = pool_of(corpus, splits, used)
    by_kind: Counter[str] = Counter()
    proposals = propose(corpus, pool, by_kind)
    dropped = Counter({f"article: {reason}": n for reason, n in by_kind.items()})
    dropped["pool: used_in_training"] = sum(splits.get(cid) == "train" for cid in used)
    closed = {cid for cid, split in splits.items() if split != "train"} | set(used)
    proposals = uncopied(corpus, proposals, closed, dropped)
    for kind, count in Counter(p.kind for p in proposals).items():
        dropped[f"{kind}: free_proposals"] = count
    return draw(corpus, proposals, dropped), dropped


def candidates_path(settings: Settings) -> Path:
    return settings.local_dir / "challenge" / "candidates.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose the material of the challenge cases.")
    parser.parse_args()
    settings = Settings.load()
    corpus = Corpus(load_versions(settings.data_dir))
    used = used_in_training(settings.local_dir / "training" / "pairs.jsonl")
    chosen, dropped = select(corpus, read_splits(), used)
    path = candidates_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{c.model_dump_json()}\n" for c in chosen), "utf-8")
    for reason, count in sorted(dropped.items()):
        print(f"{reason}: {count}")
    for kind in KINDS:
        of = [c for c in chosen if c.kind == kind]
        dev = sum(c.part == "dev" for c in of)
        print(f"{kind}: {len(of)} candidates ({dev} dev, {len(of) - dev} eval)")


if __name__ == "__main__":
    main()

"""Draw the benchmark splits from the hash of the commit that fixed the protocol.

Ranks, changes and dates come from SHA-256 of the seed and the article, so the draw does not
depend on the order of the corpus or on the version of a random number generator.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from millesime.article_text import article_text
from millesime.bench.eligibility import (
    FREEZE,
    WINDOW_START,
    Change,
    ChangeKind,
    Side,
    change_kind,
    fiscalqa_cids,
    is_clean,
    screen,
)
from millesime.config import Settings
from millesime.data.corpus import CORPUS_PATH, QUESTIONS_PATH, RawVersion, load_versions
from millesime.store.intervals import resolve_intervals

PROTOCOL_PATH = "docs/PREREGISTRATION.md"
QUOTAS_PATH = "data/splits/quotas.json"

# Question dates keep this far from the start and the end of their version.
_DATE_MARGIN = timedelta(days=15)
_MIN_TRAINING_CHARS = 200
# Refusal and dateless reserves stop here, so that the rest of the corpus is left for training.
_POOL_PER_CASE = 5
# Two refusals about an article that was not there for every one about a date before the corpus.
_REFUSAL_PATTERN = ("a", "a", "c")
_SHINGLE = 5
_NEAR_COPY = 0.6
_PURPOSES = (
    "fiscalqa",
    "eligible",
    "change",
    "old_date",
    "new_date",
    "dateless",
    "refusal",
    "train",
)
_ARTICLE_CATEGORIES = ("explicit_twin", "implicit_date", "comparison")
_SPLITS = ("dev", "calibration", "test")

Split = Literal["fiscalqa", "dev", "calibration", "test", "train"]


class ProtocolError(RuntimeError):
    """The draw would not be tied to a committed protocol."""


class SplitQuota(BaseModel, frozen=True):
    """Cases per category. `refusal` counts the refusal cases that name an article.

    `outside_corpus` cases need no article: the draw ignores them, the generator reads them.
    """

    model_config = ConfigDict(extra="forbid")

    explicit_twin: int
    implicit_date: int
    comparison: int
    refusal: int
    outside_corpus: int
    dateless: int


class Quotas(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    dev: SplitQuota
    calibration: SplitQuota
    test: SplitQuota

    def of(self, split: str) -> SplitQuota:
        return {"dev": self.dev, "calibration": self.calibration, "test": self.test}[split]


class SplitRow(BaseModel, frozen=True):
    cid: str
    num: str
    code_id: str
    split: Split
    category: str
    rank: int
    old_version: str = ""
    new_version: str = ""
    old_date: date | None = None
    new_date: date | None = None
    change_index: int | None = None
    clean: bool | None = None
    """Whether the drawn change leaves every other amount of its passage alone."""
    refusal_kind: Literal["a", "c", ""] = ""
    """(a) created after the window opens, or ended; (c) in the corpus since its first day."""
    change_kind: ChangeKind | Literal[""] = ""


class SplitTable(BaseModel, frozen=True):
    protocol_commit: str
    seeds: dict[str, str]
    quotas: Quotas
    rows: tuple[SplitRow, ...]
    rules: dict[str, int] = {}
    """How many articles each rule of the draw touched."""

    @property
    def counts(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for row in self.rows:
            split = counts.setdefault(row.split, {})
            category = row.category or "all"
            split[category] = split.get(category, 0) + 1
        return counts


def apportion(total: int, weights: Sequence[int]) -> list[int]:
    """Divide `total` in the ratio of `weights` by largest remainder; ties go to the first."""
    whole = sum(weights)
    if whole == 0:
        return [0] * len(weights)
    shares = [divmod(total * weight, whole) for weight in weights]
    counts = [share for share, _ in shares]
    order = sorted(range(len(weights)), key=lambda i: -shares[i][1])
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


def _hash(seed: str, *parts: str) -> str:
    return hashlib.sha256(":".join((seed, *parts)).encode()).hexdigest()


def _shuffled(seed: str, cids: Iterable[str]) -> list[str]:
    return sorted(cids, key=lambda cid: _hash(seed, cid))


class NearCopies:
    """Articles of which a first or last version is largely the same text as one of another's.

    Largely means that 60% of the 5-word shingles of the shorter one are in the other. Ends
    are compared crosswise too, because renumbering moves a text from one article to another.
    """

    def __init__(self, first: dict[str, RawVersion], last: dict[str, RawVersion]) -> None:
        self._shingled: defaultdict[str, list[int]] = defaultdict(list)
        self._texts: list[tuple[str, set[tuple[str, ...]]]] = []
        self._postings: defaultdict[tuple[str, ...], list[int]] = defaultdict(list)
        for versions in (first, last):
            for cid, version in versions.items():
                number = len(self._texts)
                shingles = _shingles(version)
                self._shingled[cid].append(number)
                self._texts.append((cid, shingles))
                for shingle in shingles:
                    self._postings[shingle].append(number)

    def of(self, cid: str) -> set[str]:
        copies: set[str] = set()
        for own in self._shingled.get(cid, []):
            shingles = self._texts[own][1]
            shared = Counter(n for shingle in shingles for n in self._postings[shingle])
            copies |= {
                self._texts[n][0]
                for n, count in shared.items()
                if count >= _NEAR_COPY * min(len(shingles), len(self._texts[n][1]))
            }
        return copies - {cid}


def _shingles(version: RawVersion) -> set[tuple[str, ...]]:
    """Empty for a text shorter than one shingle, which is too little to call a copy."""
    words = re.findall(r"\w+", article_text(version.html, version.text).lower())
    return {tuple(words[i : i + _SHINGLE]) for i in range(len(words) - _SHINGLE + 1)}


def _first_and_last(
    versions: Sequence[RawVersion],
) -> tuple[dict[str, RawVersion], dict[str, RawVersion]]:
    by_id = {v.version_id: v for v in versions}
    first: dict[str, RawVersion] = {}
    last: dict[str, RawVersion] = {}
    for interval in resolve_intervals(versions):
        if interval.valid_from <= FREEZE:
            first.setdefault(interval.cid, by_id[interval.version_id])
            last[interval.cid] = by_id[interval.version_id]
    return first, last


def near_copies(versions: Sequence[RawVersion]) -> NearCopies:
    return NearCopies(*_first_and_last(versions))


def _one_per_group(seed: str, cids: set[str], copies: NearCopies) -> set[str]:
    """One article of each group linked by near copies, chosen by the seed."""
    kept: set[str] = set()
    seen: set[str] = set()
    for cid in _shuffled(seed, cids):
        if cid in seen:
            continue
        kept.add(cid)
        group = [cid]
        while group:
            member = group.pop()
            if member not in seen:
                seen.add(member)
                group += copies.of(member) & cids
    return kept


def _refusal_pool(
    seed: str, absent: set[str], early: set[str], weights: Sequence[int]
) -> list[list[tuple[str, str]]]:
    """Per split (article, kind), following the pattern from rank 1, each article once."""
    queues: dict[str, Iterator[str]] = {
        "a": iter(_shuffled(seed, absent)),
        "c": iter(_shuffled(seed, early)),
    }
    taken: set[str] = set()

    def take(kind: str) -> str | None:
        cid = next((c for c in queues[kind] if c not in taken), None)
        if cid is not None:
            taken.add(cid)
        return cid

    size = min(_POOL_PER_CASE * sum(weights), len(absent | early))
    pools: list[list[tuple[str, str]]] = []
    for count in apportion(size, weights):
        pool: list[tuple[str, str]] = []
        for rank in range(count):
            wanted = _REFUSAL_PATTERN[rank % len(_REFUSAL_PATTERN)]
            for kind in (wanted, "c" if wanted == "a" else "a"):
                if (cid := take(kind)) is not None:
                    pool.append((cid, kind))
                    break
        pools.append(pool)
    return pools


def _drawn_day(seed: str, cid: str, side: Side) -> date:
    """Uniform over the days of the window at least 15 days from both ends of the version.

    `valid_to` is the first day the version no longer covers.
    """
    first = max(side.valid_from, WINDOW_START) + _DATE_MARGIN
    last = min(side.valid_to - _DATE_MARGIN, FREEZE) if side.valid_to else FREEZE
    offset = int(_hash(seed, cid, side.version_id), 16) % ((last - first).days + 1)
    return first + timedelta(days=offset)


def draw(
    protocol_commit: str,
    versions: Sequence[RawVersion],
    quotas: Quotas,
    *,
    fiscal_cids: Collection[str] | None = None,
) -> SplitTable:
    """Ranked pools that share no article; generation takes ranks until a quota is filled."""
    fiscal = (
        fiscalqa_cids(Settings.load().data_dir) if fiscal_cids is None else frozenset(fiscal_cids)
    )
    seeds = {
        purpose: hashlib.sha256(f"{protocol_commit}:{purpose}".encode()).hexdigest()
        for purpose in _PURPOSES
    }
    screening = screen(versions, fiscal_cids=fiscal)

    first, latest = _first_and_last(versions)
    by_id = {v.version_id: v for v in versions}
    end: dict[str, date] = {}
    created_late: set[str] = set()
    early: set[str] = set()
    long_enough: set[str] = set()
    for interval in resolve_intervals(versions):
        if interval.valid_from > FREEZE:
            continue
        cid, version = interval.cid, by_id[interval.version_id]
        if cid not in end:
            (early if interval.valid_from <= WINDOW_START else created_late).add(cid)
        end[cid] = interval.valid_to or date.max
        if len(article_text(version.html, version.text)) >= _MIN_TRAINING_CHARS:
            long_enough.add(cid)
    # A hole between two versions is missing text in the corpus, so it does not count.
    absent = created_late | {cid for cid, last_end in end.items() if last_end <= FREEZE}
    assert first.keys() == latest.keys()
    copies = NearCopies(first, latest)

    changes: dict[str, list[Change]] = {}
    for change in screening.changes:
        changes.setdefault(change.cid, []).append(change)

    rows: list[SplitRow] = []
    claimed: set[str] = set()

    def row(cid: str, split: Split, category: str, rank: int) -> SplitRow:
        claimed.add(cid)
        return SplitRow(
            cid=cid,
            num=latest[cid].num,
            code_id=latest[cid].code_id,
            split=split,
            category=category,
            rank=rank,
        )

    def whole_pool(split: Split, cids: Iterable[str]) -> None:
        for rank, cid in enumerate(_shuffled(seeds[split], cids), start=1):
            rows.append(row(cid, split, "", rank))

    whole_pool("fiscalqa", fiscal & latest.keys())

    candidates = changes.keys() - claimed
    fiscal_copies = {cid for cid in candidates if copies.of(cid) & fiscal}
    kept = _one_per_group(seeds["eligible"], candidates - fiscal_copies, copies)
    rules = {
        "eligible_articles": len(changes),
        "near_copy_of_fiscalqa_dropped": len(fiscal_copies),
        "near_copy_eligible_dropped": len(candidates - fiscal_copies - kept),
    }
    # A dropped article serves no pool.
    claimed |= candidates - kept
    ranked = _shuffled(seeds["eligible"], kept)
    article_quotas = [
        [getattr(quotas.of(split), category) for category in _ARTICLE_CATEGORIES]
        for split in _SPLITS
    ]
    start = 0
    for split, size, weights in zip(
        _SPLITS,
        apportion(len(ranked), [sum(w) for w in article_quotas]),
        article_quotas,
        strict=True,
    ):
        for category, count in zip(_ARTICLE_CATEGORIES, apportion(size, weights), strict=True):
            for rank, cid in enumerate(ranked[start : start + count], start=1):
                found = changes[cid]
                tidy = [i for i, c in enumerate(found) if is_clean(c)]
                fresh = [i for i in tidy if change_kind(found[i]) != "restated_in_euros"]
                clean = bool(tidy)
                choices = fresh or tidy or list(range(len(found)))
                index = choices[int(_hash(seeds["change"], cid), 16) % len(choices)]
                change = found[index]
                rows.append(
                    row(cid, split, category, rank).model_copy(
                        update={
                            "old_version": change.old.version_id,
                            "new_version": change.new.version_id,
                            "old_date": _drawn_day(seeds["old_date"], cid, change.old),
                            "new_date": _drawn_day(seeds["new_date"], cid, change.new),
                            "change_index": index,
                            "clean": clean,
                            "change_kind": change_kind(change),
                        }
                    )
                )
            start += count

    weights = [quotas.of(split).dateless for split in _SPLITS]
    unclaimed = _shuffled(seeds["dateless"], screening.replaced_cids - changes.keys() - claimed)
    dateless = unclaimed[: _POOL_PER_CASE * sum(weights)]
    rules["dateless_candidates"] = len(unclaimed)
    rules["dateless_beyond_cap"] = len(unclaimed) - len(dateless)
    start = 0
    for split, count in zip(_SPLITS, apportion(len(dateless), weights), strict=True):
        for rank, cid in enumerate(dateless[start : start + count], start=1):
            rows.append(row(cid, split, "dateless", rank))
        start += count

    named = {cid for cid in latest if latest[cid].num} - claimed
    pools = _refusal_pool(
        seeds["refusal"],
        absent & named,
        early & named,
        [quotas.of(split).refusal for split in _SPLITS],
    )
    for split, pool in zip(_SPLITS, pools, strict=True):
        for rank, (cid, kind) in enumerate(pool, start=1):
            rows.append(row(cid, split, "refusal", rank).model_copy(update={"refusal_kind": kind}))
    taken = Counter(kind for pool in pools for _, kind in pool)
    rules["refusal_a_candidates"] = len(absent & named)
    rules["refusal_c_candidates"] = len(early & named)
    rules["refusal_taken_a"] = taken["a"]
    rules["refusal_taken_c"] = taken["c"]
    rules["refusal_beyond_cap"] = len((absent | early) & named) - taken.total()

    held = {r.cid for r in rows}
    copied = {cid for cid in long_enough - claimed if copies.of(cid) & held}
    rules["near_copy_removed_from_train"] = len(copied)
    whole_pool("train", long_enough - claimed - copied)

    drawn = [r for r in rows if r.old_date]
    rules["drawn_clean"] = sum(bool(r.clean) for r in drawn)
    for kind, count in Counter(r.change_kind for r in drawn).items():
        rules[f"drawn_{kind}"] = count

    order = ["fiscalqa", *_SPLITS, "train"]
    categories = ["", *_ARTICLE_CATEGORIES, "refusal", "dateless"]
    rows.sort(key=lambda r: (order.index(r.split), categories.index(r.category), r.rank))
    return SplitTable(
        protocol_commit=protocol_commit,
        seeds=seeds,
        quotas=quotas,
        rows=tuple(rows),
        rules=rules,
    )


def write(table: SplitTable, directory: Path, dataset_sha256: dict[str, str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(SplitRow.model_fields), lineterminator="\n")
    writer.writeheader()
    for row in table.rows:
        record = row.model_dump(mode="json")
        if row.clean is not None:
            record["clean"] = "true" if row.clean else "false"
        writer.writerow(record)
    (directory / "articles.csv").write_bytes(buffer.getvalue().encode())
    manifest = {
        "protocol_commit": table.protocol_commit,
        "seeds": table.seeds,
        "dataset_sha256": dataset_sha256,
        "counts": table.counts,
        "rules": table.rules,
        "quotas": table.quotas.model_dump(),
    }
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (directory / "manifest.json").write_bytes(text.encode())


def read_protocol(root: Path, commit: str) -> tuple[str, Quotas]:
    """The full commit id and its quotas, if protocol and quotas are committed as they are."""

    def git(*args: str) -> bytes:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)
        if done.returncode != 0:
            raise ProtocolError(done.stderr.decode().strip())
        return done.stdout

    full = git("rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    committed: dict[str, bytes] = {}
    for path in (PROTOCOL_PATH, QUOTAS_PATH):
        committed[path] = git("show", f"{full}:{path}")
        working = root / path
        if not working.is_file() or working.read_bytes() != committed[path]:
            raise ProtocolError(f"{path} differs from commit {full}")
    return full, Quotas.model_validate_json(committed[QUOTAS_PATH])


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the benchmark splits.")
    parser.add_argument("--protocol-commit", required=True)
    commit: str = parser.parse_args().protocol_commit
    try:
        full, quotas = read_protocol(Path.cwd(), commit)
    except ProtocolError as error:
        sys.exit(f"refusing to draw: {error}")
    data_dir = Settings.load().data_dir
    table = draw(full, load_versions(data_dir), quotas)
    digests = {
        path: hashlib.sha256((data_dir / path).read_bytes()).hexdigest()
        for path in (CORPUS_PATH, QUESTIONS_PATH)
    }
    write(table, Path(QUOTAS_PATH).parent, digests)
    for split, categories in table.counts.items():
        print(split, categories)


if __name__ == "__main__":
    main()

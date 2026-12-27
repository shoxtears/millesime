"""Draw the benchmark splits from the hash of the commit that fixed the protocol.

Ranks, changes and dates come from SHA-256 of the seed and the article, so the draw does not
depend on the order of the corpus or on the version of a random number generator.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from collections.abc import Callable, Collection, Iterable, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from millesime.article_text import article_text
from millesime.bench.eligibility import (
    FREEZE,
    WINDOW_START,
    Change,
    Side,
    fiscalqa_cids,
    is_clean,
    screen,
)
from millesime.config import Settings
from millesime.data.corpus import CORPUS_PATH, QUESTIONS_PATH, RawVersion, load_versions
from millesime.store.intervals import resolve_intervals

PROTOCOL_PATH = "docs/PREREGISTRATION.md"
QUOTAS_PATH = "data/splits/quotas.json"

_MIN_TRAINING_CHARS = 200
# Refusal and dateless reserves stop here, so that the rest of the corpus is left for training.
_POOL_PER_CASE = 5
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
    """(a) not in force on some date of the window; (c) in the corpus since its first day."""


class SplitTable(BaseModel, frozen=True):
    protocol_commit: str
    seeds: dict[str, str]
    quotas: Quotas
    rows: tuple[SplitRow, ...]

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


def _alternate(first: Sequence[str], second: Sequence[str], size: int) -> list[tuple[str, str]]:
    """Up to `size` of (article, kind), taking kind (a) and (c) in turn, each article once."""
    queues = {"a": iter(first), "c": iter(second)}
    taken: dict[str, str] = {}
    kind = "a"
    while len(taken) < size and queues:
        if kind in queues:
            cid = next((c for c in queues[kind] if c not in taken), None)
            if cid is None:
                del queues[kind]
            else:
                taken[cid] = kind
        kind = "c" if kind == "a" else "a"
    return list(taken.items())


def _drawn_day(seed: str, cid: str, side: Side) -> date:
    """Uniform over the interval inside the window, leaving out its first 15 days."""
    first = max(side.valid_from, WINDOW_START) + timedelta(days=15)
    last = min(side.valid_to - timedelta(days=1) if side.valid_to else FREEZE, FREEZE)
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

    by_id = {v.version_id: v for v in versions}
    covered: dict[str, date] = {}
    gaps: set[str] = set()
    early: set[str] = set()
    long_enough: set[str] = set()
    latest: dict[str, RawVersion] = {}
    for interval in resolve_intervals(versions):
        if interval.valid_from > FREEZE:
            continue
        cid, version = interval.cid, by_id[interval.version_id]
        if cid not in latest and interval.valid_from <= WINDOW_START:
            early.add(cid)
        # Intervals come by date, so a start after what is covered so far leaves a gap.
        if interval.valid_from > covered.get(cid, WINDOW_START):
            gaps.add(cid)
        covered[cid] = interval.valid_to or date.max
        latest[cid] = version
        if len(article_text(version.html, version.text)) >= _MIN_TRAINING_CHARS:
            long_enough.add(cid)
    gaps |= {cid for cid, end in covered.items() if end <= FREEZE}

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

    ranked = _shuffled(seeds["eligible"], changes.keys() - claimed)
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
                choices = [i for i, c in enumerate(found) if is_clean(c)]
                clean = bool(choices)
                choices = choices or list(range(len(found)))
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
                        }
                    )
                )
            start += count

    def capped(category: str, pool: Callable[[int], list[tuple[str, str]]]) -> None:
        """Divide the first `_POOL_PER_CASE` articles per case between the splits."""
        weights = [getattr(quotas.of(split), category) for split in _SPLITS]
        ranked = pool(_POOL_PER_CASE * sum(weights))
        start = 0
        for split, count in zip(_SPLITS, apportion(len(ranked), weights), strict=True):
            for rank, (cid, kind) in enumerate(ranked[start : start + count], start=1):
                rows.append(
                    row(cid, split, category, rank).model_copy(update={"refusal_kind": kind})
                )
            start += count

    capped(
        "dateless",
        lambda size: [
            (cid, "")
            for cid in _shuffled(
                seeds["dateless"], screening.replaced_cids - changes.keys() - claimed
            )[:size]
        ],
    )
    named = {cid for cid in latest if latest[cid].num} - claimed
    capped(
        "refusal",
        lambda size: _alternate(
            _shuffled(seeds["refusal"], (gaps & named) - claimed),
            _shuffled(seeds["refusal"], (early & named) - claimed),
            size,
        ),
    )

    whole_pool("train", long_enough - claimed)

    order = ["fiscalqa", *_SPLITS, "train"]
    categories = ["", *_ARTICLE_CATEGORIES, "refusal", "dateless"]
    rows.sort(key=lambda r: (order.index(r.split), categories.index(r.category), r.rank))
    return SplitTable(protocol_commit=protocol_commit, seeds=seeds, quotas=quotas, rows=tuple(rows))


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

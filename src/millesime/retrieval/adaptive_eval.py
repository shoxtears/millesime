"""How few chunks the cross-encoder can read: `python -m millesime.retrieval.adaptive_eval`.

`score` keeps the fused order and the score of every chunk for each question and gold date,
`choose` replays the policies of `millesime.retrieval.adaptive` over them without a model or
the database, and `time` measures the searches of the policies that matter. Only ids, hashes,
ranks and scores are written, never a question. Every figure is over questions that have an
answer in the corpus: the others have no gold version to rank.
"""

import argparse
import hashlib
import json
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import psycopg
from pydantic import BaseModel, JsonValue, ValidationError

from millesime.config import Settings
from millesime.evals.runs import load_split
from millesime.index.embed import load_embedder
from millesime.index.spec import BGE_M3, SPECS
from millesime.retrieval.adaptive import (
    FULL,
    POLICIES,
    Policy,
    Retriever,
    arrange,
    read_scores,
)
from millesime.retrieval.cache import (
    _code_digest,  # pyright: ignore[reportPrivateUsage]
    _corpus_digest,  # pyright: ignore[reportPrivateUsage]
)
from millesime.retrieval.candidates import Connection, require_vectors, vector_digest
from millesime.retrieval.evaluate import Query, dev_queries, percentiles, repository_state
from millesime.retrieval.hits import Hit
from millesime.retrieval.rerank import CrossEncoderReranker, Reranker

REPORT_PATH = Path("reports/adaptive_rerank.json")
RULE = (
    "On dev, among the policies under which no question loses a gold version it has at rank 1 "
    "with depth 40, the one that reads the fewest chunks on average; ties go to a fixed depth "
    "before an adaptive policy, then to the higher threshold. Calibration is only counted."
)
SCOPE = "Mean chunks read and search times are over questions that have an answer in the corpus."
_TIMES_ARE = (
    "Warm pages: each question is searched once, untimed, before its timed searches. "
    "Every policy stands at each position equally often, up to one."
)
_EMBEDDER = BGE_M3.name
_SPLITS = ("dev", "calibration")
_FIRST = 8
_HITS = 10
_WARM_UP = 5
_SEED = 0


class Scored(BaseModel, frozen=True):
    hash: str
    score: float
    articles: list[tuple[str, str]]
    """The (cid, version_id) that hold the chunk on the date."""


class Row(BaseModel, frozen=True):
    """One question on one gold date, its chunks in fused order."""

    question_id: str
    on: date
    cid: str
    version_id: str
    stamp: dict[str, str]
    """Data and code digests and model keys the scores were computed from."""
    commit: str
    """Where it was scored; not in the stamp, so that an unrelated commit keeps the row."""
    chunks: list[Scored]


@dataclass(frozen=True, slots=True)
class Figures:
    """Questions, against full depth: a comparison loses if either of its dates does."""

    rank1_of: int
    rank1_kept: int
    rank1_lost: int
    first8_of: int
    first8_kept: int
    first8_lost: int
    mean_read: float
    """Chunks read, on average over the searches."""


@dataclass(frozen=True, slots=True)
class _Ref:
    hash: bytes
    cid: str
    version_id: str


def _replay(row: Row, policy: Policy) -> tuple[list[_Ref], int]:
    """The ranking under `policy`, and the chunks it read."""
    scores = read_scores(
        policy, len(row.chunks), lambda start, end: [c.score for c in row.chunks[start:end]]
    )
    refs = [_Ref(bytes.fromhex(c.hash), cid, v) for c in row.chunks for cid, v in c.articles]
    return arrange([bytes.fromhex(c.hash) for c in row.chunks], refs, scores), len(scores)


def _gold_rank(row: Row, ranked: Sequence[_Ref]) -> int | None:
    gold = (row.cid, row.version_id)
    return next((i for i, r in enumerate(ranked, 1) if (r.cid, r.version_id) == gold), None)


def differs(row: Row, policy: Policy, hits: Sequence[Hit], read: int) -> tuple[bool, bool]:
    """Whether a live search ranked other chunks than the replay, and read to another depth."""
    ranked, replayed = _replay(row, policy)
    return [h.chunk_hash for h in hits] != [r.hash for r in ranked[:_HITS]], read != replayed


def compare(rows: Sequence[Row], policy: Policy) -> Figures:
    had: dict[int, set[str]] = {1: set(), _FIRST: set()}
    lost: dict[int, set[str]] = {1: set(), _FIRST: set()}
    read = 0
    for row in rows:
        full = _gold_rank(row, _replay(row, FULL)[0])
        ranked, count = _replay(row, policy)
        rank = _gold_rank(row, ranked)
        read += count
        for cut in had:
            if full is not None and full <= cut:
                had[cut].add(row.question_id)
                if rank is None or rank > cut:
                    lost[cut].add(row.question_id)
    return Figures(
        rank1_of=len(had[1]),
        rank1_kept=len(had[1] - lost[1]),
        rank1_lost=len(lost[1]),
        first8_of=len(had[_FIRST]),
        first8_kept=len(had[_FIRST] - lost[_FIRST]),
        first8_lost=len(lost[_FIRST]),
        mean_read=read / len(rows),
    )


def table(rows: Sequence[Row]) -> dict[str, Figures]:
    return {policy.name: compare(rows, policy) for policy in POLICIES}


def choose(figures: dict[str, Figures]) -> Policy:
    def preference(policy: Policy) -> tuple[float, bool, float]:
        threshold = policy.threshold
        return figures[policy.name].mean_read, threshold is not None, -(threshold or 0.0)

    return min((p for p in POLICIES if figures[p.name].rank1_lost == 0), key=preference)


def _queries(split: str) -> list[Query]:
    return dev_queries(load_split(split))


def _dataset_sha256(split: str) -> str:
    return hashlib.sha256(Path(f"data/bench/{split}.jsonl").read_bytes()).hexdigest()


def _scores_path(split: str) -> Path:
    return Settings.load().local_dir / "adaptive" / f"{split}.jsonl"


def _read_rows(path: Path) -> list[Row]:
    """A line cut short by a stopped run is left out."""
    if not path.exists():
        return []
    rows: list[Row] = []
    for line in path.read_text().splitlines():
        try:
            rows.append(Row.model_validate_json(line))
        except ValidationError:
            continue
    return rows


def stamp(conn: Connection, dataset_sha256: str, embedder: str) -> dict[str, str]:
    """What the scores depend on: the result cache's digests of the store and of the code."""
    return {
        "dataset_sha256": dataset_sha256,
        "corpus": _corpus_digest(conn),
        "code": _code_digest(),
        "vectors": vector_digest(conn, embedder),
        "embedder": embedder,
        "reranker": CrossEncoderReranker.key,
    }


def _commit() -> str:
    state = repository_state()
    return state.commit + ("-dirty" if state.dirty else "")


def _score(split: str) -> None:
    settings = Settings.load()
    queries = _queries(split)
    key = SPECS[_EMBEDDER].key
    path = _scores_path(split)
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        require_vectors(conn, key, _EMBEDDER)
        current = stamp(conn, _dataset_sha256(split), key)
        commit = _commit()
        done = {(r.question_id, r.on): r for r in _read_rows(path) if r.stamp == current}
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        partial.write_text("".join(row.model_dump_json() + "\n" for row in done.values()))
        partial.replace(path)
        missing = [q for q in queries if (q.question_id, q.on) not in done]
        print(f"{split}: {len(queries) - len(missing)} of {len(queries)} already scored")
        if not missing:
            return
        reranker = CrossEncoderReranker(settings.local_dir)
        retriever = Retriever(conn, load_embedder(_EMBEDDER), reranker, FULL)
        with path.open("a") as file:
            for count, query in enumerate(missing, 1):
                ordered, found = retriever.candidates(query.prompt, query.on)
                texts = {p.hash: p.content for p in found}
                scores = reranker.score(query.prompt, [texts[digest] for digest in ordered])
                chunks = [
                    Scored(
                        hash=digest.hex(),
                        score=score,
                        articles=sorted((p.cid, p.version_id) for p in found if p.hash == digest),
                    )
                    for digest, score in zip(ordered, scores, strict=True)
                ]
                row = Row(
                    question_id=query.question_id,
                    on=query.on,
                    cid=query.cid,
                    version_id=query.version_id,
                    stamp=current,
                    commit=commit,
                    chunks=chunks,
                )
                file.write(row.model_dump_json() + "\n")
                file.flush()
                if count % 25 == 0 or count == len(missing):
                    print(f"{split}: {count} of {len(missing)} scored", flush=True)


def _scored(split: str) -> list[Row]:
    """The rows of a split, refused unless they are all there and of one scoring."""
    rows = _read_rows(_scores_path(split))
    wanted = {(q.question_id, q.on) for q in _queries(split)}
    current = (_dataset_sha256(split), CrossEncoderReranker.key)
    if (
        {(r.question_id, r.on) for r in rows} != wanted
        or len(rows) != len(wanted)
        or any((r.stamp["dataset_sha256"], r.stamp["reranker"]) != current for r in rows)
        or any(r.stamp != rows[0].stamp for r in rows)
    ):
        raise SystemExit(f"the scores of {split} are not complete: run `score --split {split}`")
    return rows


def _commits(rows: Sequence[Row]) -> list[JsonValue]:
    found: list[JsonValue] = []
    found.extend(sorted({r.commit for r in rows}))
    return found


def _choose() -> None:
    dev = _scored("dev")
    figures = table(dev)
    chosen = choose(figures)
    calibration: JsonValue = None
    if _scores_path("calibration").exists():
        rows = _scored("calibration")
        differing = sorted(
            key
            for key in dev[0].stamp.keys() | rows[0].stamp.keys()
            if key != "dataset_sha256" and dev[0].stamp.get(key) != rows[0].stamp.get(key)
        )
        if differing:
            raise SystemExit(
                f"dev and calibration were not scored alike ({', '.join(differing)}): "
                "run `score` again on both"
            )
        counts = compare(rows, chosen)
        calibration = {
            "digests": dict(rows[0].stamp),
            "scored_at": _commits(rows),
            "searches": len(rows),
            "rank1_of": counts.rank1_of,
            "rank1_lost": counts.rank1_lost,
            "first8_of": counts.first8_of,
            "first8_lost": counts.first8_lost,
        }
    state = repository_state()
    report: dict[str, JsonValue] = {
        "commit": state.commit,
        "dirty": state.dirty,
        "rule": RULE,
        "scope": SCOPE,
        "embedder": dev[0].stamp["embedder"],
        "reranker": dev[0].stamp["reranker"],
        "dev": {
            "digests": dict(dev[0].stamp),
            "scored_at": _commits(dev),
            "searches": len(dev),
            "policies": {
                name: {
                    "rank1_kept": f.rank1_kept,
                    "rank1_of": f.rank1_of,
                    "first8_kept": f.first8_kept,
                    "first8_of": f.first8_of,
                    "mean_read": round(f.mean_read, 2),
                }
                for name, f in figures.items()
            },
        },
        "chosen": chosen.name,
        "calibration": calibration,
    }
    _write(report)
    for name, f in figures.items():
        print(
            f"{name:14} rank 1 {f.rank1_kept}/{f.rank1_of}  "
            f"first 8 {f.first8_kept}/{f.first8_of}  read {f.mean_read:.1f}"
        )
    print(f"chosen: {chosen.name}")
    print(f"calibration: {json.dumps(calibration) if calibration else 'not scored'}")


def _write(report: dict[str, JsonValue]) -> None:
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")


def orders(names: Sequence[str], count: int, seed: int) -> list[list[str]]:
    """The order of the policies for each of `count` questions.

    Rotations of a shuffled order, shuffled anew once each has had every position.
    """
    shuffle = random.Random(seed)
    base: list[str] = []
    found: list[list[str]] = []
    for number in range(count):
        shift = number % len(names)
        if shift == 0:
            base = shuffle.sample(list(names), len(names))
        found.append(base[shift:] + base[:shift])
    return found


class _Counting:
    """The reranker, counting the chunks it is asked to read."""

    def __init__(self, reranker: Reranker) -> None:
        self.key = reranker.key
        self.read = 0
        self._reranker = reranker

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.read += len(passages)
        return self._reranker.score(query, passages)


def _time(split: str, count: int) -> None:
    if not REPORT_PATH.exists():
        raise SystemExit("run `choose` first")
    report: dict[str, JsonValue] = json.loads(REPORT_PATH.read_text())
    by_name = {policy.name: policy for policy in POLICIES}
    names = dict.fromkeys(("fixed-40", "fixed-8", "fixed-16", str(report["chosen"])))
    settings = Settings.load()
    queries = _queries(split)
    size = min(count, len(queries))
    # Spread over the whole split, which may be ordered by article.
    sample = [queries[i * len(queries) // size] for i in range(size)]
    rows = {(r.question_id, r.on): r for r in _scored(split)}
    seconds: dict[str, list[float]] = {name: [] for name in names}
    ranked_differs = dict.fromkeys(names, 0)
    depth_differs = dict.fromkeys(names, 0)
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        require_vectors(conn, SPECS[_EMBEDDER].key, _EMBEDDER)
        embedder = load_embedder(_EMBEDDER)
        reranker = _Counting(CrossEncoderReranker(settings.local_dir))
        retrievers = {n: Retriever(conn, embedder, reranker, by_name[n]) for n in names}
        # The same queries to the database as every policy, and no chunk read.
        pages = Retriever(conn, embedder, reranker, by_name["fixed-0"])
        for query in sample[:_WARM_UP]:
            for retriever in retrievers.values():
                retriever.search(query.prompt, query.on, _HITS)
        planned = orders(list(names), size, _SEED)
        for number, (query, order) in enumerate(zip(sample, planned, strict=True), 1):
            pages.search(query.prompt, query.on, _HITS)
            for name in order:
                reranker.read = 0
                started = time.perf_counter()
                hits = retrievers[name].search(query.prompt, query.on, _HITS)
                seconds[name].append(time.perf_counter() - started)
                row = rows[query.question_id, query.on]
                ranked, depth = differs(row, by_name[name], hits, reranker.read)
                ranked_differs[name] += ranked
                depth_differs[name] += depth
            if number % 10 == 0 or number == size:
                print(f"{number} of {size} timed", flush=True)
    timings = {name: percentiles(of) for name, of in seconds.items()}
    state = repository_state()
    report["time"] = {
        "commit": state.commit,
        "dirty": state.dirty,
        "split": split,
        "dataset_sha256": _dataset_sha256(split),
        "searches": size,
        "seed": _SEED,
        "note": _TIMES_ARE,
        "seconds": {name: dict(timing) for name, timing in timings.items()},
        "unlike_replay": {
            name: {"ranked": ranked_differs[name], "depth": depth_differs[name]} for name in names
        },
    }
    _write(report)
    for name, timing in timings.items():
        print(
            f"{name:14} median {timing['p50']}s  p95 {timing['p95']}s  unlike the replay: "
            f"{ranked_differs[name]} rankings, {depth_differs[name]} depths"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="score the fused chunks of a split; resumable")
    score.add_argument("--split", required=True, choices=_SPLITS)
    commands.add_parser("choose", help="the table of policies and the choice; no model")
    timed = commands.add_parser("time", help="wall time of a search per policy")
    timed.add_argument("--split", default="dev", choices=_SPLITS)
    timed.add_argument("--queries", type=int, default=60)
    arguments = parser.parse_args()
    if arguments.command == "score":
        _score(arguments.split)
    elif arguments.command == "choose":
        _choose()
    else:
        _time(arguments.split, arguments.queries)


if __name__ == "__main__":
    main()

"""Would the answers change with fewer passages reranked: `python -m millesime.agent.depth_replay`.

The stored runs of the agent and of the single search on dev and calibration (first sample)
are run again with the reranker reading 40 (control), 16 and 8 passages, from stored replies
only: the first prompt without one marks the question as changed, and no model is called. The
rule is in `docs/adr/0007-how-many-passages-to-rerank.md`. The report holds counts only, never
a question, a query or a case id.

Cross-encoder scores are kept under `.local/`, so a stopped run continues where it was.
"""

import argparse
import hashlib
import json
import re
import sqlite3
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import psycopg
from pydantic import BaseModel, JsonValue

from millesime.agent.graph import agent
from millesime.agent.outcome import Outcome, System
from millesime.agent.single import single_pass
from millesime.config import Settings
from millesime.index.embed import load_embedder
from millesime.index.spec import BGE_M3, SPECS
from millesime.llm import (
    LLM,
    LLMRequest,
    LLMResponse,
    Recording,
    RecordingMissing,
    RecordStore,
    Transport,
)
from millesime.llm.sqlite import connect, create_database
from millesime.retrieval.adaptive import Policy, Retriever
from millesime.retrieval.arms import RERANK_DEPTH
from millesime.retrieval.candidates import require_vectors
from millesime.retrieval.evaluate import repository_state
from millesime.retrieval.rerank import CrossEncoderReranker, Reranker
from millesime.store.query import Store

REPORT_PATH = Path("reports/depth_replay.json")
RUNS_PATH = Path("reports/confirmatory.json")
TIMES_PATH = Path("reports/adaptive_rerank.json")
RULE = (
    "A smaller depth passes if at most 2 of the 240 cases of dev and calibration are fully right "
    "today in the agent's stored run and hold a changed question, one whose replay meets a "
    "prompt without a stored reply or ends in another answer; "
    "otherwise it is undecided, and 40 stays served whatever the count."
)
NOTE = (
    "Stored replies only, first sample. A question that does not come back with 40 passages is "
    "left out of every count and counted as control_failed. The passages of a changed question "
    "are compared in the first prompt that differs. A question that met another prompt with a "
    "stored reply and ends in the same answer is not changed and is counted apart. The cost is "
    "what the agent's "
    "stored run paid for the changed questions, without the judge."
)
SHALLOW = (16, 8)
DEPTHS = (RERANK_DEPTH, *SHALLOW)
_SPLITS = ("dev", "calibration")
_SYSTEMS = ("single_pass", "agent")
_ALLOWED_LOSS = 2
_PROGRESS = 25
# What a changed question shows at its first difference.
_CHANGES = ("other_passages", "same_passages_other_order_or_text", "not_compared")
# Another prompt was met, but its reply was stored too and the answer is the same.
_SAME_ANSWER = "other_prompt_same_answer"
_UNCHANGED = ("same", _SAME_ANSWER)
_PASSAGE = re.compile(r'<passage label="[^"]*" ([^>]*)>')
_SCHEMA = "CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, score REAL NOT NULL)"


class ReadOnlyRecords(RecordStore):
    """The stored replies and the committed packs; the local file is opened read only."""

    def __init__(self, local: Path, packs: Path | None) -> None:
        self._local = local
        self._packs = packs

    def get(self, key: str) -> Recording | None:
        with closing(sqlite3.connect(f"{self._local.resolve().as_uri()}?mode=ro", uri=True)) as db:
            row = db.execute("SELECT body FROM recordings WHERE key = ?", (key,)).fetchone()
        return self._packed.get(key) if row is None else Recording.model_validate_json(row[0])

    def put(self, recording: Recording) -> None:
        raise RuntimeError("a replay records nothing")


class Replay(LLM):
    """Stored replies only, with the requests of a run kept in order.

    In replay mode `LLM` raises `RecordingMissing` before it builds a transport, reads a key or
    opens a ledger.
    """

    def __init__(self, records: RecordStore, transport: Transport | None = None) -> None:
        super().__init__(mode="replay", ledger=None, records=records, transport=transport)
        self.requests: list[LLMRequest] = []

    def call(self, request: LLMRequest, *, cancelled: threading.Event | None = None) -> LLMResponse:
        self.requests.append(request)
        return super().call(request, cancelled=cancelled)


class KeptScores:
    """A reranker that scores each (query, passage) once, in memory and in a local file."""

    def __init__(self, reranker: Reranker, path: Path) -> None:
        self.key = reranker.key
        self.computed = 0
        self._reranker = reranker
        self._path = path
        create_database(path, _SCHEMA)
        with connect(path) as db:
            self._scores: dict[str, float] = dict(db.execute("SELECT key, score FROM scores"))

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        keys = [self._key(query, passage) for passage in passages]
        missing = {k: p for k, p in zip(keys, passages, strict=True) if k not in self._scores}
        if missing:
            scores = self._reranker.score(query, list(missing.values()))
            new = dict(zip(missing, scores, strict=True))
            with connect(self._path) as db:
                db.executemany("INSERT OR REPLACE INTO scores VALUES (?, ?)", new.items())
            self._scores |= new
            self.computed += len(new)
        return [self._scores[key] for key in keys]

    def _key(self, query: str, passage: str) -> str:
        return hashlib.sha256(json.dumps([self.key, query, passage]).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Replayed:
    """One stored question of one system."""

    split: str
    system: str
    case_id: str
    right: bool
    """Whether the whole case is fully right in the stored run."""
    cost_nanousd: int
    depths: Mapping[int, str] | None
    """One of `_UNCHANGED` or of the changes per shallow depth; None when the control failed."""


class _Score(BaseModel):
    grounded: bool


class _Item(BaseModel):
    case_id: str
    score: _Score
    outcomes: dict[str, Outcome]


def replay_question(
    systems: Mapping[int, System], llm: Replay, stored: Outcome
) -> dict[int, str] | None:
    """What became of the question at each shallow depth; None when the control failed."""
    same, control = _again(systems[RERANK_DEPTH], llm, stored)
    if not same:
        return None
    found: dict[int, str] = {}
    for depth in SHALLOW:
        same, requests = _again(systems[depth], llm, stored)
        if not same:
            found[depth] = _change(control, requests)
        elif [r.key() for r in requests] == [r.key() for r in control]:
            found[depth] = "same"
        else:
            found[depth] = _SAME_ANSWER
    return found


def _again(system: System, llm: Replay, stored: Outcome) -> tuple[bool, list[LLMRequest]]:
    """Whether the stored answer comes back, and the prompts asked for."""
    llm.requests = []
    try:
        outcome = system.run(stored.question, sample=0)
    except RecordingMissing:
        return False, llm.requests
    same = (outcome.answer, outcome.stopped_by) == (stored.answer, stored.stopped_by)
    return same, llm.requests


def _change(control: Sequence[LLMRequest], requests: Sequence[LLMRequest]) -> str:
    """Compare the passages where the two runs first part.

    Without such a place (every prompt was stored, or it holds no passage) nothing is compared.
    """
    for before, after in zip(control, requests, strict=False):
        if before.key() == after.key():
            continue
        held, shown = (sorted(_PASSAGE.findall(r.prompt)) for r in (before, after))
        if not held and not shown:
            break
        return _CHANGES[0] if held != shown else _CHANGES[1]
    return _CHANGES[2]


def counts(results: Sequence[Replayed], *, cost: bool) -> dict[str, JsonValue]:
    """The counts of one system."""
    counted = [r for r in results if r.depths is not None]
    failed = [r for r in results if r.depths is None]
    depths: dict[str, JsonValue] = {}
    for depth in SHALLOW:
        changed = [r for r in counted if r.depths and r.depths[depth] not in _UNCHANGED]
        other = sum(r.depths is not None and r.depths[depth] == _SAME_ANSWER for r in counted)
        cases = {(r.split, r.case_id): r.right for r in changed}
        entry: dict[str, JsonValue] = {
            "same": len(counted) - len(changed) - other,
            _SAME_ANSWER: other,
            "changed": len(changed),
            "cases_with_a_changed_question": len(cases),
            "of_these_fully_right_today": sum(cases.values()),
            "first_difference": {
                name: sum(r.depths is not None and r.depths[depth] == name for r in changed)
                for name in _CHANGES
            },
        }
        if cost:
            entry["agent_stored_cost_of_changed_questions_usd_without_judge"] = round(
                sum(r.cost_nanousd for r in changed) / 1e9, 4
            )
        depths[str(depth)] = entry
    return {
        "cases": len({(r.split, r.case_id) for r in results}),
        "questions_counted": len(counted),
        "control_failed": len(failed),
        "cases_with_a_control_failed_question": len({(r.split, r.case_id) for r in failed}),
        "depths": depths,
    }


def verdict(results: Sequence[Replayed], depth: int) -> dict[str, JsonValue]:
    """The rule over the agent's questions.

    A case that is fully right today and holds a question whose control failed, and no changed
    one, is unknown: `passes` needs it to fit under the limit too.
    """
    lost = {
        (r.split, r.case_id)
        for r in results
        if r.right and r.depths is not None and r.depths[depth] not in _UNCHANGED
    }
    unknown = {(r.split, r.case_id) for r in results if r.right and r.depths is None} - lost
    return {
        "verdict": "passes" if len(lost) + len(unknown) <= _ALLOWED_LOSS else "undecided",
        "fully_right_cases_with_a_changed_question": len(lost),
        "fully_right_cases_unknown": len(unknown),
    }


def summary(results: Sequence[Replayed], splits: Sequence[str]) -> dict[str, JsonValue]:
    table: dict[str, JsonValue] = {}
    for name in (*splits, "both"):
        table[name] = {
            system: counts(
                [r for r in results if r.system == system and name in (r.split, "both")],
                cost=system == "agent",
            )
            for system in _SYSTEMS
        }
    agents = [r for r in results if r.system == "agent"]
    return {
        "splits": table,
        "agent_verdict": {str(depth): verdict(agents, depth) for depth in SHALLOW},
    }


def _run_ids(splits: Sequence[str]) -> dict[str, dict[str, str]]:
    """The first sample of each stored run."""
    listed = json.loads(RUNS_PATH.read_text())["systems"]
    return {split: {system: listed[split][system][0] for system in _SYSTEMS} for split in splits}


def _items(run_id: str, limit: int | None) -> list[_Item]:
    # split("\n"), not splitlines(): reply text may contain U+2028.
    lines = (Path("runs") / run_id / "items.jsonl").read_text().split("\n")
    return [_Item.model_validate_json(line) for line in lines if line][:limit]


def _times() -> dict[str, JsonValue]:
    """Median seconds of a search, as `adaptive_eval time` measured them."""
    measured = json.loads(TIMES_PATH.read_text())["time"]["seconds"]
    p50 = {depth: float(measured[f"fixed-{depth}"]["p50"]) for depth in DEPTHS}
    return {
        "source": str(TIMES_PATH),
        "p50": {str(depth): seconds for depth, seconds in p50.items()},
        "p50_saved": {str(d): round(p50[RERANK_DEPTH] - p50[d], 4) for d in SHALLOW},
    }


def _run(splits: Sequence[str], limit: int | None) -> list[Replayed]:
    # Its signature holds a bare `Mapping`; the one argument passed here is a bool.
    from langsmith.run_helpers import (
        tracing_context,  # pyright: ignore[reportUnknownVariableType]
    )

    settings = Settings.load()
    runs = _run_ids(splits)
    stored = [
        (split, system, item)
        for split in splits
        for system in _SYSTEMS
        for item in _items(runs[split][system], limit)
    ]
    total = sum(len(item.outcomes) for _, _, item in stored)
    llm = Replay(ReadOnlyRecords(settings.local_dir / "records.sqlite", settings.recordings_dir))
    found: list[Replayed] = []
    failed = done = 0
    started = time.monotonic()
    # Otherwise LangGraph sends the question to LangSmith where the environment names it.
    with (
        psycopg.connect(settings.database_url, autocommit=True) as conn,
        tracing_context(enabled=False),
    ):
        require_vectors(conn, SPECS[BGE_M3.name].key, BGE_M3.name)
        embedder = load_embedder(BGE_M3.name)
        scores = KeptScores(
            CrossEncoderReranker(settings.local_dir),
            settings.local_dir / "depth_replay" / "scores.sqlite",
        )
        store = Store(conn)
        systems: dict[str, dict[int, System]] = {name: {} for name in _SYSTEMS}
        for depth in DEPTHS:
            retriever = Retriever(conn, embedder, scores, Policy((depth,)))
            systems["agent"][depth] = agent(retriever, store, llm, today=settings.today)
            systems["single_pass"][depth] = single_pass(retriever, store, llm, today=settings.today)
        for split, system, item in stored:
            for outcome in item.outcomes.values():
                depths = replay_question(systems[system], llm, outcome)
                found.append(
                    Replayed(
                        split,
                        system,
                        item.case_id,
                        item.score.grounded,
                        outcome.cost_nanousd,
                        depths,
                    )
                )
                done += 1
                failed += depths is None
                if done % _PROGRESS == 0 or done == total:
                    print(
                        f"{done} of {total} questions, {failed} control failed, "
                        f"{scores.computed} pairs scored, {time.monotonic() - started:.0f} s",
                        flush=True,
                    )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=_SPLITS, help="one split; writes no report")
    parser.add_argument("--limit", type=int, help="first N cases of a split; writes no report")
    arguments = parser.parse_args()
    splits = (arguments.split,) if arguments.split else _SPLITS
    results = _run(splits, arguments.limit)
    found = summary(results, splits)
    print(json.dumps(found, indent=2))
    if arguments.split or arguments.limit is not None:
        print("partial run: no report written")
        return
    state = repository_state()
    report: dict[str, JsonValue] = {
        "commit": state.commit,
        "dirty": state.dirty,
        "rule": RULE,
        "note": NOTE,
        "runs": {split: dict(ids) for split, ids in _run_ids(splits).items()},
        "seconds_per_search": _times(),
        **found,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"written: {REPORT_PATH}")


if __name__ == "__main__":
    main()

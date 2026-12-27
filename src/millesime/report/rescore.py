"""The stored answers of every run, scored again with today's scorer and compared."""

import json
from dataclasses import dataclass, field
from pathlib import Path

from millesime.evals.aggregate import RankedVersion
from millesime.evals.cases import Period, VersionFacts, score_case
from millesime.report.corpus import Corpus
from millesime.report.gold import Gold, load_gold
from millesime.report.roles import (
    BenchItem,
    RetrievalItem,
    RoleError,
    load_roles,
    read_items,
    read_manifest,
    retrieval_runs,
)
from millesime.retrieval.evaluate import REPORT_PATH, Query, recall_table
from millesime.schema import BenchCase


@dataclass
class Rescored:
    checked: list[str] = field(default_factory=list[str])
    skipped: list[str] = field(default_factory=list[str])
    """Runs with no stored score to compare with, and unlisted runs on an older dataset."""
    problems: list[str] = field(default_factory=list[str])


def rescore(root: Path, *, corpus: Corpus) -> Rescored:
    result = Rescored()
    roles = load_roles(root)
    listed = {run for of in roles.systems.values() for ids in of.values() for run in ids}
    listed |= {run for ids in roles.sonnet.values() for run in ids}
    listed |= {run for of in roles.exploratory.values() for run in of.values()}
    summaries = _retrieval_summaries(root)
    try:
        retrieval_runs(root, roles)
    except RoleError as error:
        result.problems.append(str(error))
    golds: dict[str, Gold | None] = {}
    for path in sorted(root.glob("runs/*/manifest.json")):
        directory = path.parent
        manifest = read_manifest(directory)
        keys = _keys(directory / manifest.results_path)
        if "ranked" in keys:
            _retrieval(result, directory, summaries.get(directory.name))
        elif "score" in keys:
            split = manifest.split
            if split not in golds:
                golds[split] = load_gold(split, root)
            gold = golds[split]
            recorded = manifest.dataset_sha256.get(f"{split}.jsonl")
            if gold is None:
                result.problems.append(f"{directory.name}: no gold for the split {split}")
            elif recorded != gold.sha256:
                message = f"{directory.name}: {split} changed since the run"
                (result.problems if directory.name in listed else result.skipped).append(message)
            else:
                _bench(result, directory, gold.cases, corpus)
        else:
            result.skipped.append(f"{directory.name}: no stored score")
    return result


def _keys(path: Path) -> set[str]:
    with path.open("rb") as file:
        first = file.readline()
    return set(json.loads(first)) if first.strip() else set()


def _retrieval_summaries(root: Path) -> dict[str, object]:
    path = root / REPORT_PATH
    if not path.is_file():
        return {}
    entries = json.loads(path.read_bytes())
    return {e["run_id"]: e["recall"] for e in entries.values() if "run_id" in e}


def _retrieval(result: Rescored, directory: Path, stored: object) -> None:
    if stored is None:
        result.skipped.append(f"{directory.name}: no stored score")
        return
    items = read_items(directory, RetrievalItem)
    queries = [Query(i.question_id, "", i.on, i.gold[0], i.gold[1], i.stratum) for i in items]
    rankings = {
        (i.question_id, i.on): [RankedVersion(cid=c, version_id=v) for c, v in i.ranked]
        for i in items
    }
    result.checked.append(directory.name)
    if recall_table(queries, rankings) != stored:
        result.problems.append(f"{directory.name}: recall differs from {REPORT_PATH}")


def _bench(result: Rescored, directory: Path, cases: list[BenchCase], corpus: Corpus) -> None:
    by_id = {case.case_id: case for case in cases}
    result.checked.append(directory.name)
    for item in read_items(directory, BenchItem):
        case = by_id.get(item.case_id)
        if case is None:
            result.problems.append(f"{directory.name}: {item.case_id} is not in the split")
            continue
        answers = {question: outcome.answer for question, outcome in item.outcomes.items()}
        cited = [p.version_id for q in case.questions for p in q.propositions]
        cited += [c.version_id for a in answers.values() if a for c in a.claims]
        judgements = {
            q.question_id: [v.judgement for v in item.verdicts if v.question_id == q.question_id]
            for q in case.questions
        }
        try:
            score = score_case(answers, case, _facts(corpus, cited), judgements)
        except Exception as error:
            # A missing verdict or answer is a finding about the record, not a crash of the gate.
            result.problems.append(f"{directory.name}: {item.case_id}: {error!r}")
            continue
        if score != item.score:
            result.problems.append(
                f"{directory.name}: {item.case_id} scores differently from the stored result"
            )


def _facts(corpus: Corpus, version_ids: list[str]) -> dict[str, VersionFacts]:
    """A version the corpus does not know is left out: a claim that cites one is wrong."""
    facts: dict[str, VersionFacts] = {}
    for version_id in dict.fromkeys(version_ids):
        if (version := corpus.version(version_id)) is None:
            continue
        periods = tuple(
            Period(valid_from=v.valid_from, valid_to=v.valid_to)
            for v in corpus.timeline(version.cid)
            if v.version_id == version_id
        )
        facts[version_id] = VersionFacts(text=version.text, periods=periods)
    return facts

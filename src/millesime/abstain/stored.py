"""Run records read back: rows to fit and calibrate on, and a gate applied to them.

Nothing here calls a model.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from millesime.abstain.features import Features, checked, features
from millesime.abstain.gate import Gate, Row, calibrated_for, decide
from millesime.agent.confirmatory import Configuration
from millesime.agent.evaluate import configuration
from millesime.agent.outcome import Outcome
from millesime.answer.verifier import Versions
from millesime.data.corpus import FiscalQuestion
from millesime.evals.cases import CaseScore, QuestionScore
from millesime.evals.fiscalqa import FiscalResponse, Nugget, score_fiscalqa
from millesime.evals.runs import RunManifest
from millesime.schema import Answer

# Fitting and calibration runs: only dev ones may mix commits, when nothing they ran differs.
_MAY_MIX_COMMITS = ("dev", "fiscalqa")


class _Item(BaseModel):
    """One line of `items.jsonl`: a bench case, or a FiscalQA question."""

    outcomes: dict[str, Outcome] | None = None
    score: CaseScore | None = None
    qid: str | None = None
    outcome: Outcome | None = None
    response_text: str = ""


class _Recorded(BaseModel):
    """What `config.json` of a run holds beyond the arguments of `millesime.agent.evaluate`."""

    model_config = ConfigDict(extra="ignore")

    limit: int | None
    first_cases: int | None
    depth: int
    max_calls: int
    configuration: Configuration | None = None


@dataclass(frozen=True)
class Run:
    manifest: RunManifest
    configuration: Configuration
    partial: bool
    """Made with `--limit` or `--first-cases`."""
    items: tuple[_Item, ...]

    @property
    def system(self) -> str:
        return self.manifest.arm.split(":")[0]

    def outcomes(self) -> dict[str, Outcome]:
        found: dict[str, Outcome] = {}
        for item in self.items:
            found.update(item.outcomes or {})
            if item.qid is not None and item.outcome is not None:
                found[item.qid] = item.outcome
        return found


@dataclass(frozen=True)
class Pair:
    """Samples 0 and 1 of one system over one question set; sample 0 is the one shown."""

    first: Run
    second: Run

    @property
    def split(self) -> str:
        return self.first.manifest.split


@dataclass(frozen=True)
class Applied:
    """`answers` is keyed by question id; `cases` is empty for a run without case scores."""

    answers: dict[str, Answer | None]
    cases: tuple[CaseScore, ...]


def load_run(directory: Path) -> Run:
    manifest = RunManifest.model_validate_json((directory / "manifest.json").read_bytes())
    content = (directory / manifest.results_path).read_bytes()
    # split, not splitlines: a text may contain U+2028.
    items = tuple(_Item.model_validate_json(line) for line in content.split(b"\n") if line)
    record = (directory / "config.json").read_bytes()
    recorded = _Recorded.model_validate_json(record)
    partial = recorded.limit is not None or recorded.first_cases is not None
    return Run(manifest, _configuration(manifest, record, recorded), partial, items)


def _configuration(manifest: RunManifest, record: bytes, recorded: _Recorded) -> Configuration:
    """The configuration the run recorded, or the one its recorded arguments make.

    A record without one does not say which date prompt it used or what weights a folder held:
    those two are then taken from the code and files as they are now.
    """
    if recorded.configuration is not None:
        return recorded.configuration
    arguments = TypeAdapter(dict[str, JsonValue]).validate_python(json.loads(record))
    made = configuration(argparse.Namespace(**arguments))
    return made.model_copy(
        update={
            "prompts_hash": manifest.prompts_hash,
            "depth": None if made.depth is None else recorded.depth,
            "max_calls": None if made.max_calls is None else recorded.max_calls,
        }
    )


def pairs(directories: Sequence[Path], system: str) -> dict[str, Pair]:
    """Per split. Both samples are whole, committed and ran the same thing on the same data."""
    found: dict[str, dict[int, Run]] = {}
    for directory in directories:
        run = load_run(directory)
        if run.system != system:
            raise ValueError(f"{directory} is a run of {run.system}, not of {system}")
        if run.manifest.git_dirty:
            raise ValueError(f"{directory} was run with uncommitted changes")
        if run.partial:
            raise ValueError(f"{directory} was run with a limit on its cases")
        samples = found.setdefault(run.manifest.split, {})
        if run.manifest.seed in samples:
            raise ValueError(f"two runs of sample {run.manifest.seed} on {run.manifest.split}")
        samples[run.manifest.seed] = run
    return {split: _pair(split, samples) for split, samples in found.items()}


def bench_rows(pair: Pair, store: Versions, unit_of: Mapping[str, str]) -> list[Row]:
    """One row per answered question, filed under `unit_of[case_id]`."""
    second = pair.second.outcomes()
    rows: list[Row] = []
    for item in pair.first.items:
        if item.score is None or item.outcomes is None:
            raise ValueError(f"run {pair.first.manifest.run_id} has no case scores")
        for question in item.score.questions:
            outcome = item.outcomes[question.question_id]
            if _answered(outcome):
                row = _features(outcome, second[question.question_id], store)
                rows.append((row, question.error, unit_of[item.score.case_id]))
    return rows


def fiscal_rows(
    pair: Pair,
    store: Versions,
    questions: Sequence[FiscalQuestion],
    nuggets: Mapping[str, Sequence[Nugget]],
) -> list[Row]:
    second = pair.second.outcomes()
    article = {question.qid: question.article_cid for question in questions}
    rows: list[Row] = []
    for item in pair.first.items:
        qid, outcome = item.qid, item.outcome
        if qid is None or outcome is None:
            raise ValueError(f"run {pair.first.manifest.run_id} is not a FiscalQA run")
        if _answered(outcome):
            error = fiscal_error(qid, item.response_text, nuggets)
            rows.append((_features(outcome, second[qid], store), error, article[qid]))
    return rows


def fiscal_error(qid: str, response_text: str, nuggets: Mapping[str, Sequence[Nugget]]) -> bool:
    """Shown, and at least one required nugget of the public rubric is not met.

    FiscalQA has no claim-level gold, so this is a proxy for the error of the protocol. The
    rubric looks for patterns and numbers anywhere in the text: an incomplete answer that
    states nothing wrong counts as an error, and a wrong claim beside the expected number, or
    a number met by a quote, does not. An empty text is an answer that was not shown.
    """
    if not response_text:
        return False
    response = FiscalResponse(qid=qid, model="", condition="", response_text=response_text)
    return not score_fiscalqa([response], nuggets=nuggets).questions[0].strict


def apply_gate(gate: Gate, sample0: Path, sample1: Path, *, store: Versions) -> Applied:
    """The stored run as the safety layer would have shown it.

    A withheld answer becomes a refusal, so its question is neither shown nor an error, and
    grounded only where gold asks for a refusal. Other scores stay as the run recorded them.
    """
    (pair,) = pairs((sample0, sample1), gate.system).values()
    if gate.configuration != calibrated_for(pair.first.configuration):
        raise ValueError(f"the gate {gate.version} was not calibrated on runs set up like these")
    second = pair.second.outcomes()
    answers: dict[str, Answer | None] = {}
    for question_id, outcome in pair.first.outcomes().items():
        answer = outcome.answer
        if answer is not None and _answered(outcome):
            found = _features(outcome, second[question_id], store)
            answer = decide(answer, found, gate)
        answers[question_id] = answer
    given = pair.first.outcomes()
    cases = tuple(
        _gated(item.score, {q for q, a in answers.items() if a != given[q].answer})
        for item in pair.first.items
        if item.score is not None
    )
    return Applied(answers, cases)


def _gated(score: CaseScore, withheld: set[str]) -> CaseScore:
    questions = tuple(
        QuestionScore(
            question_id=q.question_id,
            grounded=score.category == "refusal",
            shown=False,
            error=False,
            reasons=(),
        )
        if q.question_id in withheld
        else q
        for q in score.questions
    )
    return CaseScore(
        case_id=score.case_id,
        category=score.category,
        grounded=all(q.grounded for q in questions),
        shown=any(q.shown for q in questions),
        error=any(q.error for q in questions),
        questions=questions,
    )


def _pair(split: str, samples: Mapping[int, Run]) -> Pair:
    if sorted(samples) != [0, 1]:
        raise ValueError(f"{split} needs the runs of samples 0 and 1, got {sorted(samples)}")
    first, second = samples[0], samples[1]
    a, b = first.manifest, second.manifest
    if calibrated_for(first.configuration) != calibrated_for(second.configuration):
        raise ValueError(f"the two samples of {split} ran with different settings")
    if a.dataset_sha256 != b.dataset_sha256:
        raise ValueError(f"the two samples of {split} ran on different data")
    if split not in _MAY_MIX_COMMITS and a.git_commit != b.git_commit:
        raise ValueError(f"the two samples of {split} ran at different commits")
    if set(first.outcomes()) != set(second.outcomes()):
        raise ValueError(f"the two samples of {split} hold different questions")
    return Pair(first, second)


def _answered(outcome: Outcome) -> bool:
    return outcome.answer is not None and outcome.answer.action == "answer"


def _features(outcome: Outcome, second: Outcome, store: Versions) -> Features:
    return features(checked(outcome, store), second)

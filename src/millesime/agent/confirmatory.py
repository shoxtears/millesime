"""The test split under PREREG section 6: who may run on it, and what a run may keep of it.

A stored item of a closed split holds no question text. A report gets it, once the
confirmatory run is over, by joining the question ids of the items with the cases read through
`millesime.evals.runs.open_test_set(reason)`, which logs that reading.
"""

import hashlib
import operator
from collections.abc import Sequence
from pathlib import Path
from typing import Self

from pydantic import BaseModel, Field, JsonValue, model_validator

from millesime.agent.outcome import Outcome, Step
from millesime.evals.confirmatory import (
    CONFIRMATORY_PATH,
    Refused,
    add_listed,
    listed,
    require_permission,
)
from millesime.evals.runs import open_test_set
from millesime.schema import BenchCase

__all__ = [
    "CONFIRMATORY_PATH",
    "EXPLORATORY",
    "Configuration",
    "Refused",
    "listed_gate",
    "open_confirmatory",
    "permit_challenge",
    "redact",
    "run_id",
    "write_confirmatory",
]

# The systems with a safety layer: PREREG section 4 has both calibrated before the test.
_GATED = ("agent", "single_pass")
# Added after the test set was opened: they decide none of the hypotheses.
EXPLORATORY = ("current_text", "current_text_told")
# Where a step keeps words of the question, or a model's rewording of it.
_WORDING = frozenset({"query", "queries", "evidence"})


class Configuration(BaseModel, frozen=True):
    """One confirmatory arm; None where the system has no such setting.

    The sample is part of it: the gate of PREREG section 5 needs two samples of an arm, and
    each is listed and run once.
    """

    system: str
    model: str
    retriever: str | None
    embedder: str | None
    passages: int | None
    cost_limit_usd: float | None
    sample: int
    prompts_hash: str
    date_prompt_hash: str
    depth: int | None
    max_calls: int | None
    gate: str | None
    """The version of the gate listed for the system."""
    first_cases: int | None
    """Only the first cases in rank order, spread over the categories; None for all."""
    exploratory: bool = Field(default=False, exclude_if=operator.not_)
    """Tells an arm of `EXPLORATORY` from a registered one. Written only when true: the entries
    and digests of the registered arms are those they were listed with."""

    @model_validator(mode="after")
    def _marked(self) -> Self:
        if self.exploratory != (self.system in EXPLORATORY):
            raise ValueError(f"exploratory is true for {EXPLORATORY} and no other system")
        return self

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]


class _Gate(BaseModel):
    """An entry under `gates`, written by `millesime.report`."""

    system: str
    version: str


def listed_gate(system: str, *, root: Path = Path(".")) -> str | None:
    entries = [_Gate.model_validate(e) for e in listed("gates", root=root)]
    return next((e.version for e in entries if e.system == system), None)


def run_id(configuration: Configuration, split: str, moment: str) -> str:
    """The id of a test run ends with its configuration and that of a challenge evaluation run
    with its sample, which is how each is found again."""
    name = f"agent-{moment}-{split}-{configuration.system}"
    if split == "challenge_eval":
        return f"{name}-s{configuration.sample}"
    return f"{name}-{configuration.digest}" if split == "test" else name


def write_confirmatory(configuration: Configuration, *, root: Path = Path(".")) -> bool:
    """False when it is listed already. The file takes effect once it is committed."""
    return add_listed("configurations", configuration, root=root)


def open_confirmatory(
    configuration: Configuration, reason: str | None, *, root: Path = Path(".")
) -> list[BenchCase]:
    """The test cases, after every condition holds; the reading is logged."""
    # Without the file, `require_permission` says what to do first.
    if (root / CONFIRMATORY_PATH).is_file():
        _check_gates(configuration, root)
    pattern = f"*-test-*-{configuration.digest}"
    require_permission("configurations", [(configuration, pattern)], reason, root=root)
    assert reason is not None
    return open_test_set(reason, root=root)


def _check_gates(configuration: Configuration, root: Path) -> None:
    for system in _GATED:
        if listed_gate(system, root=root) is None:
            raise Refused(f"no gate of {system} is listed in {CONFIRMATORY_PATH}")
    if configuration.gate != listed_gate(configuration.system, root=root):
        raise Refused("the configuration does not name the listed gate of its system")


def permit_challenge(
    configuration: Configuration, reason: str | None, *, root: Path = Path(".")
) -> None:
    """PREREG section 9, item 14: the challenge evaluation cases run once for each system and
    sample, in a configuration listed for the test split. The start is noted."""
    pattern = f"*-challenge_eval-{configuration.system}-s{configuration.sample}"
    require_permission("configurations", [(configuration, pattern)], reason, root=root)


def redact(outcome: Outcome) -> Outcome:
    """The outcome without the question, its words or a rewording of them."""
    return outcome.model_copy(
        update={
            "question": "",
            "as_of": outcome.as_of.model_copy(update={"evidence": ()}),
            "steps": _redacted(outcome.steps),
        }
    )


def _redacted(steps: Sequence[Step]) -> tuple[Step, ...]:
    return tuple(
        step.model_copy(
            update={
                # The evidence judge's summary quotes its new query.
                "summary": "" if step.node == "judge_evidence" else step.summary,
                "detail": {k: _without(v) for k, v in step.detail.items() if k not in _WORDING},
            }
        )
        for step in steps
    )


def _without(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return {k: _without(v) for k, v in value.items() if k not in _WORDING}
    if isinstance(value, list):
        return [_without(item) for item in value]
    return value

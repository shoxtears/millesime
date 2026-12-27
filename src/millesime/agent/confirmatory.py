"""The test split under PREREG section 6: who may run on it, and what a run may keep of it.

A stored item of a closed split holds no question text. A report gets it, once the
confirmatory run is over, by joining the question ids of the items with the cases read through
`millesime.evals.runs.open_test_set(reason)`, which logs that reading.
"""

import hashlib
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, JsonValue

from millesime.agent.outcome import Outcome, Step
from millesime.evals.confirmatory import (
    CONFIRMATORY_PATH,
    Refused,
    add_listed,
    require_permission,
)
from millesime.evals.runs import open_test_set
from millesime.schema import BenchCase

__all__ = [
    "CONFIRMATORY_PATH",
    "Configuration",
    "Refused",
    "open_confirmatory",
    "redact",
    "run_id",
    "write_confirmatory",
]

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

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]


def run_id(configuration: Configuration, split: str, moment: str) -> str:
    """The id of a test run ends with its configuration, which is how it is found again."""
    name = f"agent-{moment}-{split}-{configuration.system}"
    return f"{name}-{configuration.digest}" if split == "test" else name


def write_confirmatory(configuration: Configuration, *, root: Path = Path(".")) -> bool:
    """False when it is listed already. The file takes effect once it is committed."""
    return add_listed("configurations", configuration, root=root)


def open_confirmatory(
    configuration: Configuration, reason: str | None, *, root: Path = Path(".")
) -> list[BenchCase]:
    """The test cases, after every condition holds; the reading is logged."""
    pattern = f"*-test-*-{configuration.digest}"
    require_permission("configurations", [(configuration, pattern)], reason, root=root)
    assert reason is not None
    return open_test_set(reason, root=root)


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

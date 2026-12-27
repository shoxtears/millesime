"""The test split under PREREG section 6: who may run on it, and what a run may keep of it.

A stored item of a closed split holds no question text. A report gets it, once the
confirmatory run is over, by joining the question ids of the items with the cases read through
`millesime.evals.runs.open_test_set(reason)`, which logs that reading.
"""

import hashlib
import subprocess
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, JsonValue

from millesime.agent.outcome import Outcome, Step
from millesime.evals.runs import open_test_set
from millesime.schema import BenchCase

CONFIRMATORY_PATH = Path("data/confirmatory.json")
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


class _Listed(BaseModel):
    configurations: tuple[Configuration, ...] = ()


class Refused(Exception):
    """A run on the test split that the protocol does not allow. Nothing has been read."""


def run_id(configuration: Configuration, split: str, moment: str) -> str:
    """The id of a test run ends with its configuration, which is how it is found again."""
    name = f"agent-{moment}-{split}-{configuration.system}"
    return f"{name}-{configuration.digest}" if split == "test" else name


def write_confirmatory(configuration: Configuration, *, root: Path = Path(".")) -> bool:
    """False when it is listed already. The file takes effect once it is committed."""
    listed = _listed(root).configurations
    if configuration in listed:
        return False
    path = root / CONFIRMATORY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    content = _Listed(configurations=(*listed, configuration))
    path.write_text(content.model_dump_json(indent=2) + "\n")
    return True


def open_confirmatory(
    configuration: Configuration, reason: str | None, *, root: Path = Path(".")
) -> list[BenchCase]:
    """The test cases, after every condition holds; the reading is logged."""
    if reason is None or not reason.strip():
        raise Refused("the test split needs --reason")
    # `runs/` holds what runs write, the access log included.
    if _git(root, "status", "--porcelain", "--", ".", ":(exclude)runs"):
        raise Refused("the git tree has uncommitted changes")
    if not (root / CONFIRMATORY_PATH).is_file():
        raise Refused(f"{CONFIRMATORY_PATH} is missing: run --write-confirmatory and commit it")
    if configuration not in _listed(root).configurations:
        raise Refused(
            f"this configuration is not listed in {CONFIRMATORY_PATH}: "
            f"{configuration.model_dump_json()}"
        )
    # A run writes its manifest last, so an interrupted one may be replayed.
    finished = list(root.glob(f"runs/*-test-*-{configuration.digest}/manifest.json"))
    if finished:
        raise Refused(f"this configuration has already run on test: {finished[0].parent}")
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


def _listed(root: Path) -> _Listed:
    path = root / CONFIRMATORY_PATH
    return _Listed.model_validate_json(path.read_bytes()) if path.is_file() else _Listed()


def _git(root: Path, *arguments: str) -> str:
    command = ["git", "-C", str(root), *arguments]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

"""What every system returns: the answer and the record of how it was reached."""

from datetime import date
from typing import Literal, Protocol

from pydantic import BaseModel, JsonValue

from millesime.answer.verifier import Violation
from millesime.dates import AsOf
from millesime.schema import Answer

StopReason = Literal["done", "step_limit", "cost_limit", "date_unreadable"]


class Step(BaseModel, frozen=True):
    """One node of a run.

    `latency_ms` is the recorded time, with replayed calls and stored searches as first
    measured; `wall_ms` is the time that really passed (None in records from before it).
    """

    node: str
    summary: str
    detail: dict[str, JsonValue]
    cost_nanousd: int
    latency_ms: int
    wall_ms: int | None = None
    replayed_calls: int = 0
    """Model calls of the step that came from the record."""


class HitRef(BaseModel, frozen=True):
    """A passage given to the final answer, once for each date it was searched or looked up for.

    `rank` is its label number, `chunk_hash` is hex. A passage looked up by its article number
    was not ranked, so it has no score.
    """

    cid: str
    version_id: str
    chunk_hash: str
    rank: int
    score: float | None
    on: date
    origin: Literal["search", "lookup"]


class Outcome(BaseModel, frozen=True):
    """`answer` is None when nothing is shown: a limit, a date reader without a readable reply,
    or another model failure (`stopped_by` is None).

    `latency_ms` is the recorded time and `wall_ms` the time that passed, both summed over steps.
    """

    question: str
    as_of: AsOf
    answer: Answer | None
    violations: tuple[Violation, ...]
    hits: tuple[HitRef, ...]
    steps: tuple[Step, ...]
    cost_nanousd: int
    latency_ms: int
    stopped_by: StopReason | None
    wall_ms: int | None = None
    replayed_calls: int = 0


class System(Protocol):
    name: str

    def run(self, question: str, *, sample: int = 0) -> Outcome: ...

"""What the routes send; the OpenAPI schema is built from these."""

import datetime
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from millesime.answer.standing import Stand
from millesime.api.diff import Segment
from millesime.api.law import Reason
from millesime.api.settings import Mode

# `no_answer`: the run ended without one. `not_recorded`: recorded mode has nothing to replay.
Action = Literal["answer", "ask", "refuse", "no_answer", "not_recorded"]
Run = Literal["answer", "second_sample"]


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    today: date | None = None


class StepEvent(BaseModel, frozen=True):
    """`second_sample` is the run the safety layer compares the answer with."""

    node: str
    summary: str
    cost_usd: float
    latency_ms: int
    run: Run
    wall_ms: int | None = None
    replayed_calls: int = 0


class StandingView(BaseModel, frozen=True):
    """Whether the article as in force on a date asked states the amount of a claim. The last
    three are None when it had no version that day."""

    date: datetime.date
    result: Stand
    version_id: str | None
    valid_from: datetime.date | None
    valid_to: datetime.date | None


class ClaimView(BaseModel, frozen=True):
    """`quote_start` and `quote_end` are offsets into the text of the version. `standing` is
    filled for the current text only, one entry per date asked and read for certain."""

    on: date
    cid: str
    version_id: str
    num: str
    code: str
    valid_from: date
    valid_to: date | None
    subject: str
    condition: str
    value: str
    unit: str
    quote: str
    quote_start: int
    quote_end: int
    standing: tuple[StandingView, ...] = ()


class WarningView(BaseModel, frozen=True):
    claim: int
    version_id: str
    nota: str


class ViolationView(BaseModel, frozen=True):
    """The code only: the verifier's sentence repeats the amounts it rejects."""

    code: str
    claim: int | None


class Decision(BaseModel, frozen=True):
    """`gate` is None when none is fitted: the verifier alone then decides what is shown."""

    shown: bool
    withheld_by: Literal["verifier", "gate", "limit", "failure"] | None
    gate: str | None
    threshold: float | None
    score: float | None


class PassageView(BaseModel, frozen=True):
    on: date
    cid: str
    version_id: str
    num: str
    code: str
    valid_from: date
    valid_to: date | None
    text: str


class Answered(BaseModel, frozen=True):
    """The `answer` event of `/ask`, and the reply of `/static-answer`.

    `message` is the text a reader sees. `passages` are given only when recorded mode has no
    recording.
    """

    action: Action
    message: str
    dates: tuple[date, ...]
    claims: tuple[ClaimView, ...] = ()
    warnings: tuple[WarningView, ...] = ()
    violations: tuple[ViolationView, ...] = ()
    decision: Decision
    passages: tuple[PassageView, ...] = ()
    cost_usd: float
    latency_ms: int
    recorded: bool
    # Live mode: every reply was a stored one, so cost and time are those of the first run.
    replayed: bool = False


class ErrorEvent(BaseModel, frozen=True):
    message: str


class Health(BaseModel, frozen=True):
    """`unavailable` comes with status 503 and a `message`. `searches` is given in live mode
    only: whether a search can run, which asks the same database."""

    status: Literal["ok", "unavailable"]
    mode: Mode
    corpus_date: date
    system: str
    retriever: str
    shipped_by: str
    gate: str
    threshold: float | None
    message: str | None = None
    searches: bool | None = None


class PreparedDate(BaseModel, frozen=True):
    """`text` is the question to send to `/ask` for this date."""

    date: datetime.date
    text: str
    recorded: bool


class Prepared(BaseModel, frozen=True):
    """`text` holds `{date}`; `english` says it in English, without a date. `recorded` speaks of
    the shipped system and the corpus date."""

    id: str
    text: str
    english: str
    dates: tuple[PreparedDate, ...]
    # One line a reader needs to choose a date; "" for most questions.
    note: str = ""


class Questions(BaseModel, frozen=True):
    questions: tuple[Prepared, ...]


class ArticleError(BaseModel, frozen=True):
    reason: Reason
    message: str


class Diff(BaseModel, frozen=True):
    cid: str
    num: str
    old_version_id: str
    new_version_id: str
    segments: tuple[Segment, ...]
    # Set when either date is past the last day the corpus covers.
    beyond_corpus: bool
    notice: str

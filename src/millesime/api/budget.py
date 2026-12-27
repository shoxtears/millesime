"""A limit per day for the server, on top of the project ledger, and a way to stop a run."""

import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

from millesime.llm import (
    LLM,
    BudgetExceeded,
    LLMRequest,
    LLMResponse,
    RecordingMissing,
    RequestRejected,
    RetryableStatus,
    cost_nanousd,
    worst_case_input_tokens,
)
from millesime.llm.sqlite import connect, create_database

_SCHEMA = "CREATE TABLE IF NOT EXISTS spent (day TEXT PRIMARY KEY, nanousd INTEGER NOT NULL)"
# Nothing was billed when a call ends in one of these.
_FREE = (BudgetExceeded, RecordingMissing, RequestRejected, RetryableStatus)


class DailyLimit(Exception):
    pass


class Cancelled(Exception):
    """The client went away."""


def _today() -> date:
    return datetime.now(UTC).date()


class DailyBudget:
    """Kept in a file, so that restarting the server does not give the day a new budget."""

    def __init__(self, path: Path, limit_usd: float, *, today: Callable[[], date] = _today) -> None:
        self._path = path
        self._limit = round(limit_usd * 1_000_000_000)
        self._today = today
        create_database(path, _SCHEMA)

    def reserve(self, nanousd: int) -> str:
        """The day the amount counts against, to be passed to `correct`."""
        day = self._today().isoformat()
        with connect(self._path) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT nanousd FROM spent WHERE day = ?", (day,)).fetchone()
            if (row[0] if row else 0) + nanousd > self._limit:
                db.execute("ROLLBACK")
                raise DailyLimit
            self._add(db, day, nanousd)
            db.execute("COMMIT")
        return day

    def correct(self, day: str, nanousd: int) -> None:
        with connect(self._path) as db:
            self._add(db, day, nanousd)

    def spent_nanousd(self) -> int:
        with connect(self._path) as db:
            day = self._today().isoformat()
            row = db.execute("SELECT nanousd FROM spent WHERE day = ?", (day,)).fetchone()
        return row[0] if row else 0

    def _add(self, db: sqlite3.Connection, day: str, nanousd: int) -> None:
        db.execute(
            "INSERT INTO spent VALUES (?, ?) "
            "ON CONFLICT (day) DO UPDATE SET nanousd = nanousd + excluded.nanousd",
            (day, nanousd),
        )


class GuardedLLM(LLM):
    """The client of one request of the server. Only `call` is supported.

    The worst case of a call is reserved before it is sent, then corrected to its cost. A call
    already sent when the client leaves is paid for; nothing is sent after that.
    """

    def __init__(self, inner: LLM, budget: DailyBudget, cancelled: threading.Event) -> None:
        self._inner = inner
        self._budget = budget
        self._cancelled = cancelled

    def call(self, request: LLMRequest) -> LLMResponse:
        if self._cancelled.is_set():
            raise Cancelled
        size = worst_case_input_tokens(request)
        bound = cost_nanousd(request.model, size, request.max_tokens)
        day = self._budget.reserve(bound)
        try:
            response = self._inner.call(request)
        except _FREE:
            self._budget.correct(day, -bound)
            raise
        self._budget.correct(day, (0 if response.replayed else response.cost_nanousd) - bound)
        return response

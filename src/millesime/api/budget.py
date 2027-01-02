"""A limit per day for the server, on top of the project ledger, and a way to stop a run."""

import sqlite3
import threading
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path

from millesime.llm import (
    LLM,
    BatchItem,
    LLMRequest,
    LLMResponse,
    RawReply,
    RequestRejected,
    RetryableStatus,
    Transport,
    cost_nanousd,
    worst_case_input_tokens,
)
from millesime.llm.client import Cancelled as Cancelled
from millesime.llm.sqlite import connect, create_database

_SCHEMA = "CREATE TABLE IF NOT EXISTS spent (day TEXT PRIMARY KEY, nanousd INTEGER NOT NULL)"


class DailyLimit(RequestRejected):
    """A request rejected before it left, so that the client releases what it reserved."""

    def __init__(self) -> None:
        super().__init__(429, "the daily limit of this server is reached")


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


class BudgetedTransport:
    """Charges the day for every attempt to send, as the project ledger does for the project.

    The client retries inside one call, and an attempt whose outcome is unknown may have been
    billed: charging per call would miss it.
    """

    def __init__(self, inner: Transport, budget: DailyBudget) -> None:
        self._inner = inner
        self._budget = budget

    def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
        size = worst_case_input_tokens(request)
        bound = cost_nanousd(request.model, size, request.max_tokens)
        day = self._budget.reserve(bound)
        try:
            reply = self._inner.send(request, timeout=timeout)
        except (RequestRejected, RetryableStatus):
            # Nothing was billed. After any other failure the whole worst case stays.
            self._budget.correct(day, -bound)
            raise
        cost = cost_nanousd(request.model, reply.input_tokens, reply.output_tokens)
        self._budget.correct(day, cost - bound)
        return reply

    def submit_batch(self, requests: Mapping[str, LLMRequest]) -> str:
        raise NotImplementedError("the server sends no batch")

    def batch_ended(self, batch_id: str) -> bool:
        raise NotImplementedError("the server sends no batch")

    def batch_results(self, batch_id: str) -> Iterable[BatchItem]:
        raise NotImplementedError("the server sends no batch")


class GuardedLLM(LLM):
    """The client of one request of the server. Only `call` is supported.

    Nothing is sent after the client has left; a call already sent is paid for. It also notes
    whether the replies were new or stored ones.
    """

    def __init__(self, inner: LLM, cancelled: threading.Event) -> None:
        self._inner = inner
        self._cancelled = cancelled
        self._replies: list[bool] = []

    @property
    def replayed(self) -> bool:
        """True when there were replies and every one of them came from the records."""
        return bool(self._replies) and all(self._replies)

    def call(self, request: LLMRequest, *, cancelled: threading.Event | None = None) -> LLMResponse:
        """The event given to the constructor is the one that counts."""
        if self._cancelled.is_set():
            raise Cancelled
        response = self._inner.call(request, cancelled=self._cancelled)
        self._replies.append(response.replayed)
        return response

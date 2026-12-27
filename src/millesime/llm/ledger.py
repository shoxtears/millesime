"""Every paid request is reserved here, at its worst-case cost, before it is sent."""

import sqlite3
from collections.abc import Collection, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from millesime.llm.errors import BudgetExceeded
from millesime.llm.messages import LLMRequest
from millesime.llm.sqlite import connect, create_database

_NANO = 1_000_000_000
_PROJECT_CAP_USD = 50

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reservations (
    id INTEGER PRIMARY KEY,
    stage TEXT NOT NULL,
    model TEXT NOT NULL,
    kind TEXT NOT NULL,
    calls INTEGER NOT NULL,
    reserved INTEGER NOT NULL,
    settled INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'settled', 'released')),
    batch_id TEXT
);
CREATE TABLE IF NOT EXISTS batch_requests (
    reservation_id INTEGER NOT NULL REFERENCES reservations (id),
    key TEXT NOT NULL,
    request TEXT NOT NULL,
    PRIMARY KEY (reservation_id, key)
);
"""


@dataclass(frozen=True, slots=True)
class SpendLine:
    stage: str
    model: str
    calls: int
    settled_nanousd: int
    open_nanousd: int


@dataclass(frozen=True, slots=True)
class OpenBatch:
    """A submitted batch whose cost has not been settled yet."""

    reservation_id: int
    batch_id: str
    requests: dict[str, LLMRequest]


class SpendLedger:
    """SQLite file shared by the threads and processes that spend from one budget."""

    def __init__(self, path: Path, cap_usd: int = 50, contingency_usd: int = 10) -> None:
        if not 0 <= cap_usd <= _PROJECT_CAP_USD:
            raise ValueError(f"cap_usd must be between 0 and {_PROJECT_CAP_USD}")
        if not 0 <= contingency_usd <= cap_usd:
            raise ValueError("contingency_usd must be between 0 and cap_usd")
        self._path = path
        self._cap = cap_usd * _NANO
        self._contingency = contingency_usd * _NANO
        create_database(path, _SCHEMA)

    def reserve(
        self,
        stage: str,
        model: str,
        kind: Literal["call", "batch"],
        nanousd: int,
        *,
        use_contingency: bool = False,
        requests: Sequence[LLMRequest] = (),
    ) -> int:
        """`requests` are the items of a batch, stored so that another process can resume it."""
        if nanousd < 0:
            raise ValueError("a reservation cannot be negative")
        limit = self._cap if use_contingency else self._cap - self._contingency
        with self._transaction() as db:
            settled, open_ = db.execute(
                "SELECT coalesce(sum(settled), 0), "
                "coalesce(sum(CASE state WHEN 'open' THEN reserved END), 0) FROM reservations"
            ).fetchone()
            if settled + open_ + nanousd > limit:
                raise BudgetExceeded(settled=settled, open=open_, requested=nanousd, limit=limit)
            cursor = db.execute(
                "INSERT INTO reservations (stage, model, kind, calls, reserved) "
                "VALUES (?, ?, ?, ?, ?)",
                (stage, model, kind, len(requests) or 1, nanousd),
            )
            reservation_id = cursor.lastrowid
            assert reservation_id is not None
            db.executemany(
                "INSERT INTO batch_requests VALUES (?, ?, ?)",
                [(reservation_id, r.key(), r.model_dump_json()) for r in requests],
            )
        return reservation_id

    def settle(self, reservation_id: int, nanousd: int) -> None:
        """Only an open reservation changes, so two processes may finish the same batch."""
        with self._transaction() as db:
            db.execute(
                "UPDATE reservations SET state = 'settled', settled = ? "
                "WHERE id = ? AND state = 'open'",
                (nanousd, reservation_id),
            )

    def release(self, reservation_id: int) -> None:
        with self._transaction() as db:
            db.execute(
                "UPDATE reservations SET state = 'released' WHERE id = ? AND state = 'open'",
                (reservation_id,),
            )

    def set_batch_id(self, reservation_id: int, batch_id: str) -> None:
        with self._transaction() as db:
            db.execute(
                "UPDATE reservations SET batch_id = ? WHERE id = ?", (batch_id, reservation_id)
            )

    def open_batches(self, keys: Collection[str]) -> list[OpenBatch]:
        """Submitted, unsettled batches that contain at least one of `keys`."""
        with connect(self._path) as db:
            rows = db.execute(
                "SELECT r.id, r.batch_id, b.key, b.request FROM reservations r "
                "JOIN batch_requests b ON b.reservation_id = r.id "
                "WHERE r.state = 'open' AND r.batch_id IS NOT NULL ORDER BY r.id, b.rowid"
            ).fetchall()
        batches: dict[int, OpenBatch] = {}
        for reservation_id, batch_id, key, request in rows:
            batch = batches.setdefault(reservation_id, OpenBatch(reservation_id, batch_id, {}))
            batch.requests[key] = LLMRequest.model_validate_json(request)
        wanted = set(keys)
        return [batch for batch in batches.values() if not wanted.isdisjoint(batch.requests)]

    def summary(self) -> list[SpendLine]:
        with connect(self._path) as db:
            rows = db.execute(
                "SELECT stage, model, sum(calls), sum(settled), "
                "coalesce(sum(CASE state WHEN 'open' THEN reserved END), 0) "
                "FROM reservations WHERE state != 'released' "
                "GROUP BY stage, model ORDER BY stage, model"
            ).fetchall()
        return [SpendLine(*row) for row in rows]

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection]:
        # IMMEDIATE takes the write lock before reading, so two writers cannot both see room.
        with connect(self._path) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

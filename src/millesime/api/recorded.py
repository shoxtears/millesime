"""Recorded mode: no key and no model. It replays, checks, and otherwise shows the law."""

import threading
from datetime import date

import psycopg

from millesime.api.backend import OnStep
from millesime.api.models import Answered, Decision, PassageView
from millesime.api.safety import present
from millesime.api.settings import Mode
from millesime.api.shipped import Shipped
from millesime.data.corpus import CODE_NAMES
from millesime.dates import past_horizon
from millesime.dates.parser import parse
from millesime.demo.recordings import Recorded, Recordings
from millesime.retrieval.arms import build
from millesime.retrieval.candidates import Connection
from millesime.store.query import Store

_PASSAGES = 5
_NOT_RECORDED = (
    "This server runs in recorded mode: it has no answer to this question, and calls no model."
)
_PASSAGES_FOLLOW = " These passages of the law in force on {dates} share words with the question."
_NO_DATE = " No usable date was read in the question, so no passage is shown."


class RecordedBackend:
    mode: Mode = "recorded"

    def __init__(self, database_url: str, recordings: Recordings, shipped: Shipped) -> None:
        self.shipped = shipped
        self._database_url = database_url
        self._recordings = recordings
        self._replayable = recordings.configuration == shipped.digest

    def answer(
        self, question: str, today: date, *, on_step: OnStep, cancelled: threading.Event
    ) -> Answered:
        with psycopg.connect(self._database_url, autocommit=True) as connection:
            found = self._find(question, today)
            if found is None:
                return _unrecorded(connection, question, today)
            for step in found.shipped.steps:
                on_step(step, "answer")
            for step in found.second.steps if found.second else ():
                on_step(step, "second_sample")
            return present(
                found.shipped,
                store=Store(connection),
                gate=self.shipped.gate,
                second=found.second,
                recorded=True,
            )

    def current_text(self, question: str, today: date, *, cancelled: threading.Event) -> Answered:
        with psycopg.connect(self._database_url, autocommit=True) as connection:
            found = self._find(question, today)
            if found is None:
                return _unrecorded(connection, question, today, on=today)
            return present(found.current_text, store=Store(connection), gate=None, recorded=True)

    def _find(self, question: str, today: date) -> Recorded | None:
        if not self._replayable:
            return None
        return self._recordings.find(question, today)


def _unrecorded(
    connection: Connection,
    question: str,
    today: date,
    *,
    on: date | None = None,
) -> Answered:
    """`on` replaces the dates of the question, for the current text."""
    dates = (on,) if on else _dates(question, today)
    search = build("bm25", connection)
    found = tuple(
        PassageView(
            on=day,
            cid=hit.cid,
            version_id=hit.version_id,
            num=hit.num,
            code=CODE_NAMES.get(hit.code_id, hit.code_id),
            valid_from=hit.valid.start,
            valid_to=hit.valid.end,
            text=hit.text,
        )
        for day in dates
        for hit in search.search(question, day, _PASSAGES)
    )
    listed = ", ".join(day.isoformat() for day in dates)
    follow = _PASSAGES_FOLLOW.format(dates=listed) if dates else _NO_DATE
    return Answered(
        action="not_recorded",
        message=_NOT_RECORDED + follow,
        dates=dates,
        passages=found,
        decision=Decision(shown=False, withheld_by=None, gate=None, threshold=None, score=None),
        cost_usd=0.0,
        latency_ms=0,
        recorded=False,
    )


def _dates(question: str, today: date) -> tuple[date, ...]:
    """What the parser reads for certain; a date in the future has no known text."""
    parsed = parse(question, today)
    law = tuple(dict.fromkeys(c.date for c in parsed.candidates if c.role == "law"))
    clear = not parsed.unresolved and (len(law) == 1 or parsed.comparison)
    return law if clear and not any(past_horizon(day, today) for day in law) else ()

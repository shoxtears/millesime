"""What the routes ask for, and the live answer to it."""

import threading
from collections.abc import Callable
from datetime import date
from typing import Protocol

import psycopg

from millesime.agent import agent, single_pass
from millesime.agent.outcome import Outcome, Step, System
from millesime.agent.trace import listening
from millesime.api.budget import Cancelled, DailyBudget, GuardedLLM
from millesime.api.current_text import CurrentText
from millesime.api.models import Answered, Run
from millesime.api.safety import present
from millesime.api.settings import Mode
from millesime.api.shipped import Shipped
from millesime.llm import LLM
from millesime.retrieval.hits import Hit, Retriever
from millesime.store.query import Store

OnStep = Callable[[Step, Run], None]


class Backend(Protocol):
    mode: Mode
    shipped: Shipped

    def answer(
        self, question: str, today: date, *, on_step: OnStep, cancelled: threading.Event
    ) -> Answered: ...

    def current_text(
        self, question: str, today: date, *, cancelled: threading.Event
    ) -> Answered: ...


class _Shared:
    """One embedder and one connection serve every run, a search at a time."""

    def __init__(
        self, retriever: Retriever, lock: threading.Lock, cancelled: threading.Event
    ) -> None:
        self.name = retriever.name
        self.requires_date = retriever.requires_date
        self._retriever = retriever
        self._lock = lock
        self._cancelled = cancelled

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        with self._lock:
            if self._cancelled.is_set():
                raise Cancelled
            return self._retriever.search(query, as_of, k)


class LiveBackend:
    mode: Mode = "live"

    def __init__(
        self,
        database_url: str,
        llm: LLM,
        retriever: Retriever,
        static_retriever: Retriever,
        shipped: Shipped,
        budget: DailyBudget,
    ) -> None:
        self.shipped = shipped
        self._database_url = database_url
        self._llm = llm
        self._retriever = retriever
        self._static = static_retriever
        self._budget = budget
        self._lock = threading.Lock()

    def answer(
        self, question: str, today: date, *, on_step: OnStep, cancelled: threading.Event
    ) -> Answered:
        with psycopg.connect(self._database_url, autocommit=True) as connection:
            store = Store(connection)
            system = self._system(store, today, cancelled)
            first = _heard(system, question, 0, "answer", on_step)
            second = None
            # The gate compares two samples; nothing else is worth paying for twice.
            if self.shipped.gate and first.answer and first.answer.action == "answer":
                second = _heard(system, question, 1, "second_sample", on_step)
            return present(first, store=store, gate=self.shipped.gate, second=second)

    def current_text(self, question: str, today: date, *, cancelled: threading.Event) -> Answered:
        with psycopg.connect(self._database_url, autocommit=True) as connection:
            store = Store(connection)
            llm = GuardedLLM(self._llm, self._budget, cancelled)
            retriever = _Shared(self._static, self._lock, cancelled)
            outcome = CurrentText(retriever, store, llm, today=today).run(question)
            return present(outcome, store=store, gate=None)

    def _system(self, store: Store, today: date, cancelled: threading.Event) -> System:
        llm = GuardedLLM(self._llm, self._budget, cancelled)
        retriever = _Shared(self._retriever, self._lock, cancelled)
        build = agent if self.shipped.choice.system == "agent" else single_pass
        return build(retriever, store, llm, today=today)


def _heard(system: System, question: str, sample: int, run: Run, on_step: OnStep) -> Outcome:
    with listening(lambda step: on_step(step, run)):
        return system.run(question, sample=sample)

"""The account of one run: its steps, and a model client that counts and limits calls."""

import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

from opentelemetry.trace import Span
from pydantic import JsonValue

from millesime import tracing
from millesime.agent.outcome import HitRef, Outcome, Step, StopReason
from millesime.answer.verifier import Violation
from millesime.dates import AsOf, DateUnreadable
from millesime.llm import LLM, LLMRequest, LLMResponse, cost_nanousd, worst_case_input_tokens
from millesime.retrieval.cache import time_owed
from millesime.schema import Answer

_LISTENER: ContextVar[Callable[[Step], None] | None] = ContextVar("step_listener", default=None)


@contextmanager
def listening(listener: Callable[[Step], None]) -> Generator[None]:
    """Call `listener` with each step of the runs made here, as soon as it finishes.

    The systems return only the finished outcome; a context variable reaches their traces
    without a parameter on every system. `listener` must not raise.
    """
    token = _LISTENER.set(listener)
    try:
        yield
    finally:
        _LISTENER.reset(token)


class LimitReached(Exception):
    def __init__(self, reason: Literal["step_limit", "cost_limit"]) -> None:
        super().__init__(reason)
        self.reason: Literal["step_limit", "cost_limit"] = reason


class Meter(LLM):
    """The client of one run, handed to the resolver and the answerer in place of the real one.

    It refuses a call that could break a limit before it is sent: the cost check uses the
    worst case of the request, so the limit holds whatever the reply costs. Only `call` is
    supported.
    """

    def __init__(self, inner: LLM, *, max_calls: int | None, cost_limit: int | None) -> None:
        self._inner = inner
        self._max_calls = max_calls
        self._cost_limit = cost_limit
        self.responses: list[LLMResponse] = []
        self.seconds_in_calls = 0.0

    def call(self, request: LLMRequest, *, cancelled: threading.Event | None = None) -> LLMResponse:
        if self._max_calls is not None and len(self.responses) >= self._max_calls:
            raise LimitReached("step_limit")
        if self._cost_limit is not None:
            bound = cost_nanousd(
                request.model, worst_case_input_tokens(request), request.max_tokens
            )
            if sum(r.cost_nanousd for r in self.responses) + bound > self._cost_limit:
                raise LimitReached("cost_limit")
        started = time.monotonic()
        with tracing.span(
            f"chat {request.model}",
            "LLM",
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "anthropic",
                "gen_ai.request.model": request.model,
                "millesime.node": request.stage,
            },
        ) as span:
            response = self._inner.call(request, cancelled=cancelled)
            cost = response.cost_nanousd / 1e9
            tracing.put(
                span,
                {
                    "gen_ai.usage.input_tokens": response.input_tokens,
                    "gen_ai.usage.output_tokens": response.output_tokens,
                    "gen_ai.response.finish_reasons": [response.stop_reason],
                    "llm.cost.total": cost,
                    "millesime.cost_usd": cost,
                    "millesime.latency_ms": response.latency_ms,
                    "millesime.replayed": response.replayed,
                },
            )
            tracing.called(response.cost_nanousd, replayed=response.replayed)
        self.seconds_in_calls += time.monotonic() - started
        self.responses.append(response)
        return response


@dataclass
class Note:
    """What a node says about itself; filled in while it runs."""

    summary: str = ""
    detail: dict[str, JsonValue] = field(default_factory=dict[str, JsonValue])


class Trace:
    def __init__(
        self, llm: LLM, *, max_calls: int | None = None, cost_limit: int | None = None
    ) -> None:
        self.llm = Meter(llm, max_calls=max_calls, cost_limit=cost_limit)
        self.steps: list[Step] = []

    @contextmanager
    def step(self, node: str) -> Generator[Note]:
        with tracing.span(node, "CHAIN", {"millesime.node": node}) as span:
            note = Note()
            first = len(self.llm.responses)
            try:
                with self._account(node, note):
                    yield note
            finally:
                _describe(span, self.steps[-1], len(self.llm.responses) - first)

    @contextmanager
    def _account(self, node: str, note: Note) -> Generator[None]:
        first = len(self.llm.responses)
        waited = self.llm.seconds_in_calls
        owed = time_owed()
        started = time.monotonic()
        try:
            yield
        except LimitReached as limit:
            note.summary = f"stopped before a model call: {limit.reason}"
            raise
        except DateUnreadable as failure:
            note.summary = str(failure)
            raise
        finally:
            calls = self.llm.responses[first:]
            # A replayed call returns at once: its recorded latency stands for it. So does a
            # stored search result, through `time_owed`.
            wall = time.monotonic() - started
            local = wall - (self.llm.seconds_in_calls - waited)
            local = max(0.0, local + time_owed() - owed)
            self.steps.append(
                Step(
                    node=node,
                    summary=note.summary,
                    detail=note.detail,
                    cost_nanousd=sum(call.cost_nanousd for call in calls),
                    latency_ms=round(local * 1000) + sum(call.latency_ms for call in calls),
                    wall_ms=round(wall * 1000),
                    replayed_calls=sum(call.replayed for call in calls),
                )
            )
            if listener := _LISTENER.get():
                listener(self.steps[-1])

    def unread_date(self, question: str) -> Outcome:
        """Nothing is shown: the failure is not the user leaving out a date."""
        as_of = AsOf(kind="missing", dates=(), evidence=(), confidence=0.0, source="model")
        return self.outcome(question, as_of, None, stopped_by="date_unreadable")

    def outcome(
        self,
        question: str,
        as_of: AsOf,
        answer: Answer | None,
        *,
        stopped_by: StopReason | None,
        violations: tuple[Violation, ...] = (),
        hits: tuple[HitRef, ...] = (),
    ) -> Outcome:
        walls = [step.wall_ms for step in self.steps if step.wall_ms is not None]
        tracing.finished(stopped_by, sum(step.latency_ms for step in self.steps))
        return Outcome(
            question=question,
            as_of=as_of,
            answer=answer,
            violations=violations,
            hits=hits,
            steps=tuple(self.steps),
            cost_nanousd=sum(step.cost_nanousd for step in self.steps),
            latency_ms=sum(step.latency_ms for step in self.steps),
            stopped_by=stopped_by,
            wall_ms=sum(walls),
            replayed_calls=sum(step.replayed_calls for step in self.steps),
        )


def _describe(span: Span, step: Step, calls: int) -> None:
    """Counts and amounts of a finished step; of its detail, only how many passages."""
    shown, found = step.detail.get("passages"), step.detail.get("found")
    tracing.put(
        span,
        {
            "millesime.cost_usd": step.cost_nanousd / 1e9,
            "millesime.latency_ms": step.latency_ms,
            "millesime.replayed": step.replayed_calls == calls if calls else None,
            "millesime.passages.in": len(shown) if isinstance(shown, list) else None,
            "millesime.passages.out": sum(
                len(hits) for hits in found.values() if isinstance(hits, list)
            )
            if isinstance(found, dict)
            else None,
        },
    )

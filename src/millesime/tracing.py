"""OpenTelemetry spans of one question, off unless `MILLESIME_OTLP_ENDPOINT` is set.

No span holds text of the question, the plan, a query, a passage, a reply, a date or the
message of an exception: attributes go through `put`, which keeps only the names below, and an
error is its type. Names follow the OpenTelemetry GenAI conventions and OpenInference.

`python -m millesime.tracing` traces one recorded demo question (`make trace`).
"""

import logging
import os
import threading
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from opentelemetry.context import Context
from opentelemetry.trace import NoOpTracer, Span, Status, StatusCode, Tracer

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

ENDPOINT_VARIABLE = "MILLESIME_OTLP_ENDPOINT"
_PROJECT = "millesime"
# Seconds one export may take. An answer never waits for it; the end of a process can, for a few.
_EXPORT_TIMEOUT = 2.0

ALLOWED = frozenset(
    {
        "openinference.span.kind",
        "gen_ai.operation.name",
        "gen_ai.provider.name",
        "gen_ai.request.model",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "gen_ai.response.finish_reasons",
        "llm.cost.total",
        "reranker.model_name",
        "db.system.name",
        "error.type",
        "millesime.system",
        "millesime.node",
        "millesime.cost_usd",
        "millesime.latency_ms",
        "millesime.replayed",
        "millesime.passages.in",
        "millesime.passages.out",
        "millesime.stop_reason",
    }
)

Value = str | int | float | bool | Sequence[str] | None
Kind = Literal["AGENT", "CHAIN", "LLM", "RETRIEVER", "RERANKER"]


@dataclass
class Question:
    """What the spans of one question share, and what its root span adds up."""

    system: str
    span: Span
    cost_nanousd: int = 0
    latency_ms: int = 0
    calls: int = 0
    replayed_calls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


_QUESTION: ContextVar[Question | None] = ContextVar("traced_question", default=None)
_NOOP = NoOpTracer()
# The provider is never made the global one: other libraries emit spans to that one, and what
# they put in them is not checked here.
_provider: "TracerProvider | None" = None
_tracer: Tracer = _NOOP


def enabled() -> bool:
    return _provider is not None


def configure(endpoint: str | None = None) -> bool:
    """Start exporting to `endpoint` (default: the setting). Without one, nothing is set up."""
    endpoint = endpoint or os.environ.get(ENDPOINT_VARIABLE)
    if not endpoint or _provider is not None:
        return enabled()
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        url = f"{endpoint.rstrip('/').removesuffix('/v1/traces')}/v1/traces"
        resource = Resource.create(
            {"service.name": _PROJECT, "openinference.project.name": _PROJECT}
        )
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=url, timeout=_EXPORT_TIMEOUT))
        )
    except Exception as error:  # Tracing never stops the server from answering.
        logging.getLogger(__name__).warning("tracing stays off: %s", type(error).__name__)
        return False
    use(provider)
    return True


def use(provider: "TracerProvider | None") -> None:
    global _provider, _tracer
    _provider = provider
    _tracer = _NOOP if provider is None else provider.get_tracer(_PROJECT)


def shutdown() -> None:
    """Send what is waiting and stop."""
    if _provider is not None:
        _provider.shutdown()
    use(None)


def put(span: Span, attributes: Mapping[str, Value]) -> None:
    """The one way onto a span. A name that is not allowed is dropped."""
    for name, value in attributes.items():
        if name in ALLOWED and value is not None:
            span.set_attribute(name, value)


@contextmanager
def _open(tracer: Tracer, name: str, context: Context | None = None) -> Generator[Span]:
    # The SDK would record the exception's message, as an event and as the status text.
    with tracer.start_as_current_span(
        name, context=context, record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            yield span
        except BaseException as error:
            put(span, {"error.type": type(error).__name__})
            span.set_status(Status(StatusCode.ERROR))
            raise


@contextmanager
def question(system: str) -> Generator[None]:
    """The root span of one question. Spans are only made inside it."""
    # An empty context: the span starts a trace, whatever the caller's context holds.
    with _open(_tracer, "question", Context()) as span:
        asked = Question(system, span)
        put(
            span,
            {
                "openinference.span.kind": "AGENT" if system == "agent" else "CHAIN",
                "millesime.system": system,
            },
        )
        token = _QUESTION.set(asked)
        try:
            yield
        finally:
            _QUESTION.reset(token)
            put(span, {"millesime.cost_usd": asked.cost_nanousd / 1e9})
            if asked.calls:
                put(span, {"millesime.replayed": asked.replayed_calls == asked.calls})


@contextmanager
def span(name: str, kind: Kind, attributes: Mapping[str, Value] | None = None) -> Generator[Span]:
    asked = _QUESTION.get()
    with _open(_NOOP if asked is None else _tracer, name) as made:
        if asked is not None:
            put(made, {"openinference.span.kind": kind, "millesime.system": asked.system})
        put(made, attributes or {})
        yield made


def called(cost_nanousd: int, *, replayed: bool) -> None:
    """One model call of the question."""
    if asked := _QUESTION.get():
        with asked.lock:
            asked.cost_nanousd += cost_nanousd
            asked.calls += 1
            asked.replayed_calls += replayed


def finished(stop_reason: str | None, latency_ms: int) -> None:
    """One run of the question ended; the safety layer makes two."""
    if asked := _QUESTION.get():
        asked.latency_ms += latency_ms
        put(
            asked.span,
            {
                "millesime.stop_reason": stop_reason or "failed",
                "millesime.latency_ms": asked.latency_ms,
            },
        )


# The command below traces one question of the demo from its stored replies.
_DEMO_ENTRY = "farm-deficits@2009-01-01"


def demo() -> None:
    """The shipped agent on one demo question: stored replies, so no key, model call or cost;
    the search and the reranker run on the local database and models."""
    import time

    import psycopg

    # Its signature holds a bare `Mapping`; the one argument passed here is a bool.
    from langsmith.run_helpers import (
        tracing_context,  # pyright: ignore[reportUnknownVariableType]
    )

    from millesime.agent import agent, single_pass
    from millesime.api.live import retriever
    from millesime.api.settings import ApiSettings
    from millesime.api.shipped import load_shipped
    from millesime.config import Settings
    from millesime.demo.recordings import load_recordings
    from millesime.llm import LLM, LLMRequest, LLMResponse, RecordingMissing, RecordStore
    from millesime.store.query import Store

    class Paced(LLM):
        """A stored reply returns at once: wait as long as it took when it was recorded."""

        def call(
            self, request: LLMRequest, *, cancelled: threading.Event | None = None
        ) -> LLMResponse:
            response = super().call(request, cancelled=cancelled)
            time.sleep(response.latency_ms / 1000)
            return response

    if not configure():
        raise SystemExit(f"set {ENDPOINT_VARIABLE}, as `make trace` does")
    settings, api = Settings.load(), ApiSettings.load()
    shipped = load_shipped(api.reports)
    entry = next(e for e in load_recordings(api.recordings).entries if e.id == _DEMO_ENTRY)
    records = RecordStore(settings.local_dir / "records.sqlite", settings.recordings_dir)
    llm = Paced(mode="replay", ledger=None, records=records)
    search = retriever(settings, shipped.choice)
    # Outside a question, so not traced: the first search of a process loads more than it searches.
    search.search(entry.question, entry.shipped.as_of.dates[0], 1)
    build = agent if shipped.choice.system == "agent" else single_pass
    with psycopg.connect(settings.database_url, autocommit=True) as connection:
        system = build(search, Store(connection), llm, today=entry.today)
        try:
            # Otherwise LangGraph sends the question to LangSmith where the environment names it.
            with tracing_context(enabled=False), question(shipped.choice.system):
                outcome = system.run(entry.question)
        except RecordingMissing as missing:
            shutdown()
            raise SystemExit(
                f"no stored reply for a call of {_DEMO_ENTRY}; nothing was sent. {missing}"
            ) from None
    shutdown()
    print(
        f"{_DEMO_ENTRY}: {outcome.stopped_by}, {len(outcome.steps)} steps, "
        f"{outcome.replayed_calls} replayed calls, recorded cost "
        f"{outcome.cost_nanousd / 1e9:.6f} USD, {outcome.latency_ms / 1000:.1f} s"
    )


if __name__ == "__main__":
    # `-m` runs this file a second time as `__main__`; the traced code imports the module.
    from millesime import tracing

    tracing.demo()

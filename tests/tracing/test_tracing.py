import subprocess
import sys
import threading
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

sys.path.insert(0, str(Path(__file__).parents[1] / "agent"))

import agent_fakes
from agent_fakes import Articles, FakeRetriever, Scripted, answer, evidence, plan, scripted_llm

from millesime import tracing
from millesime.agent import agent
from millesime.retrieval.traced import TracedReranker

MARKER = "zzmarqueur"
QUESTION = f"Quel était le taux de la taxe {MARKER} sur les jardins au 1er mars 2012 ?"


@pytest.fixture
def exported():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing.use(provider)
    yield exporter
    tracing.shutdown()


def run(tmp_path, monkeypatch, retriever=FakeRetriever):
    monkeypatch.setitem(
        agent_fakes.LINES, "OLD900", f"Le taux de la taxe {MARKER} est fixé à 12 % de la valeur."
    )
    articles = Articles()
    replies: dict[str, list[object]] = {
        "plan": [plan(f"{MARKER} jardins")],
        "evidence": [evidence(True, "P1")],
        "answer": [answer(("P1", "2012-03-01", "OLD900"))],
    }
    llm = scripted_llm(Scripted(replies), tmp_path)
    system = agent(retriever(articles), articles, llm)
    with tracing.question("agent"):
        return system.run(QUESTION)


def everything(spans) -> str:
    """Names, attributes, events and statuses of the spans, as one text."""
    return "".join(span.to_json() for span in spans)


def test_span_tree_has_steps_calls_costs_and_no_text(tmp_path, monkeypatch, exported):
    outcome = run(tmp_path, monkeypatch)
    spans = exported.get_finished_spans()
    by_id = {span.context.span_id: span for span in spans}
    tree = [
        (span.name, by_id[span.parent.span_id].name if span.parent else None)
        for span in sorted(spans, key=lambda span: span.start_time)
    ]
    call = "chat claude-haiku-5-5"
    assert tree == [
        ("question", None),
        ("resolve_date", "question"),
        ("plan", "question"),
        (call, "plan"),
        ("search", "question"),
        ("judge_evidence", "question"),
        (call, "judge_evidence"),
        ("answer", "question"),
        (call, "answer"),
        ("verify", "question"),
    ]
    assert len({span.context.trace_id for span in spans}) == 1
    assert all(span.attributes["millesime.system"] == "agent" for span in spans)
    assert all(set(span.attributes) <= tracing.ALLOWED for span in spans)
    calls = [span for span in spans if span.name == call]
    assert calls[0].attributes["openinference.span.kind"] == "LLM"
    assert calls[0].attributes["gen_ai.request.model"] == "claude-haiku-5-5"
    assert calls[0].attributes["gen_ai.usage.input_tokens"] == 100
    assert calls[0].attributes["gen_ai.usage.output_tokens"] == 20
    assert calls[0].attributes["gen_ai.response.finish_reasons"] == ("end_turn",)
    assert calls[0].attributes["millesime.replayed"] is False
    root = next(span for span in spans if span.parent is None)
    assert root.attributes["millesime.stop_reason"] == "done"
    assert root.attributes["millesime.cost_usd"] == pytest.approx(outcome.cost_nanousd / 1e9)
    assert root.attributes["millesime.cost_usd"] == pytest.approx(
        sum(span.attributes["millesime.cost_usd"] for span in calls)
    )
    text = everything(spans)
    assert MARKER not in text
    assert not any("2012" in str(dict(span.attributes)) for span in spans)


def test_an_exception_leaves_its_type_only(tmp_path, monkeypatch, exported):
    class Failing(FakeRetriever):
        def search(self, query, as_of, k):
            raise ValueError(f"cannot search {MARKER}: {query}")

    with pytest.raises(ValueError, match=MARKER):
        run(tmp_path, monkeypatch, Failing)
    spans = exported.get_finished_spans()
    failed = {span.name: span for span in spans if span.status.status_code is StatusCode.ERROR}
    assert set(failed) == {"question", "search"}
    for span in failed.values():
        assert span.attributes["error.type"] == "ValueError"
        assert span.status.description is None
        assert not span.events
    assert MARKER not in everything(spans)


def test_the_reranker_span_counts_passages(exported):
    class Scores:
        key = "fake@1"

        def score(self, query, passages):
            return [0.5] * len(passages)

    with tracing.question("agent"):
        assert TracedReranker(Scores()).score(MARKER, [MARKER, MARKER]) == [0.5, 0.5]
    rerank = exported.get_finished_spans()[0]
    assert rerank.attributes["millesime.passages.in"] == 2
    assert rerank.attributes["millesime.passages.out"] == 2
    assert MARKER not in everything(exported.get_finished_spans())


def test_a_name_that_is_not_allowed_is_dropped_and_nothing_is_made_outside_a_question(exported):
    with tracing.span("outside", "CHAIN"):
        pass
    with tracing.question("agent"), tracing.span("inside", "CHAIN", {"input.value": MARKER}):
        pass
    assert [span.name for span in exported.get_finished_spans()] == ["inside", "question"]
    assert MARKER not in everything(exported.get_finished_spans())


def test_nothing_is_set_up_without_the_setting():
    code = (
        "import sys, threading\n"
        "import millesime.agent\n"
        "from millesime import tracing\n"
        "assert not tracing.configure()\n"
        "with tracing.question('agent'), tracing.span('step', 'CHAIN') as span:\n"
        "    assert not span.is_recording()\n"
        "assert threading.active_count() == 1\n"
        "assert not tracing.enabled()\n"
        # The SDK itself may be loaded: langsmith imports it when it is installed.
        "assert not [m for m in sys.modules if m.startswith('opentelemetry.exporter')]\n"
    )
    env = {"PATH": "/usr/bin:/bin"}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_an_absent_collector_does_not_fail_a_question(tmp_path, monkeypatch):
    # Port 9 is the discard port: nothing listens there.
    assert tracing.configure("http://127.0.0.1:9")
    try:
        outcome = run(tmp_path, monkeypatch)
        assert outcome.stopped_by == "done"
        assert threading.active_count() >= 2
    finally:
        tracing.shutdown()

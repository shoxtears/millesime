import json
import time
from datetime import date

import pytest
from agent_fakes import Articles, FakeRetriever, Scripted, answer, evidence, plan, scripted_llm

from millesime.agent import Outcome, agent, closed_book, single_pass
from millesime.answer.answerer import FUTURE_SEVERAL_REASON

QUESTION = "Quel était le taux de la taxe sur les jardins au 1er mars 2012 ?"
COMPARE = "Comparez le taux de la taxe sur les jardins au 1er mars 2012 et au 1er mars 2016."
DATELESS = "Quel est le taux de la taxe sur les jardins ?"
RIGHT = answer(("P1", "2012-03-01", "OLD900"))
# The quote of the old version under the label of the article 901: not in that passage.
WRONG = answer(("P2", "2012-03-01", "OLD900"))


def build(tmp_path, replies, system=agent, **options):
    articles = Articles()
    retriever = FakeRetriever(articles)
    transport = Scripted(replies)
    llm = scripted_llm(transport, tmp_path)
    return system(retriever, articles, llm, **options), retriever, transport


def test_answers_when_the_evidence_is_there(tmp_path):
    system, retriever, transport = build(
        tmp_path,
        {"plan": [plan("taxe jardins")], "evidence": [evidence(True, "P1")], "answer": [RIGHT]},
    )
    outcome = system.run(QUESTION)

    assert outcome.answer is not None
    assert outcome.answer.claims[0].version_id == "OLD900"
    assert outcome.violations == ()
    assert outcome.stopped_by == "done"
    assert [step.node for step in outcome.steps] == [
        "resolve_date",
        "plan",
        "search",
        "judge_evidence",
        "answer",
        "verify",
    ]
    assert [query for query, _ in retriever.calls] == [QUESTION, "taxe jardins"]
    assert outcome.hits[0].version_id == "OLD900"
    assert outcome.cost_nanousd == sum(step.cost_nanousd for step in outcome.steps) > 0
    assert transport.stages() == ["plan", "evidence", "answer"]


def test_stops_after_two_rewrites_and_refuses(tmp_path):
    lacking = [evidence(False, query=f"essai {i}") for i in (1, 2, 3)]
    system, retriever, transport = build(tmp_path, {"plan": [plan()], "evidence": lacking})
    outcome = system.run(QUESTION)

    assert outcome.answer is not None
    assert outcome.answer.action == "refuse"
    assert [query for query, _ in retriever.calls] == [QUESTION, "essai 1", "essai 2"]
    assert transport.stages() == ["plan", "evidence", "evidence", "evidence"]


def test_step_limit_shows_nothing(tmp_path):
    system, _, transport = build(
        tmp_path, {"plan": [plan()], "evidence": [evidence(True, "P1")]}, max_calls=2
    )
    outcome = system.run(QUESTION)

    assert outcome.answer is None
    assert outcome.stopped_by == "step_limit"
    assert transport.stages() == ["plan", "evidence"]
    assert "step_limit" in outcome.steps[-1].summary


def test_cost_limit_shows_nothing_and_sends_nothing_above_it(tmp_path):
    system, _, transport = build(tmp_path, {}, cost_limit_usd=0.000001)
    outcome = system.run(QUESTION)

    assert outcome.answer is None
    assert outcome.stopped_by == "cost_limit"
    assert transport.sent == []


def test_repairs_once_then_shows_the_verified_answer(tmp_path):
    system, _, transport = build(
        tmp_path,
        {"plan": [plan()], "evidence": [evidence(True, "P1")], "answer": [WRONG, RIGHT]},
    )
    outcome = system.run(QUESTION)

    assert outcome.answer is not None
    assert outcome.answer.action == "answer"
    assert "rejetée" in transport.sent[-1].prompt
    assert [step.node for step in outcome.steps][-3:] == ["verify", "repair", "verify"]


def test_an_answer_that_fails_twice_is_not_shown(tmp_path):
    system, _, _ = build(
        tmp_path,
        {"plan": [plan()], "evidence": [evidence(True, "P1")], "answer": [WRONG, WRONG]},
    )
    outcome = system.run(QUESTION)

    assert outcome.answer is not None
    assert outcome.answer.action == "refuse"
    assert outcome.violations


def test_a_missing_date_asks_back_without_calling_for_an_answer(tmp_path):
    for system_under_test in (agent, single_pass, closed_book):
        directory = tmp_path / system_under_test.__name__
        directory.mkdir()
        articles = Articles()
        transport = Scripted({"dates": [{"operation": "the tax", "mentions": []}]})
        llm = scripted_llm(transport, directory)
        if system_under_test is closed_book:
            system = closed_book(articles, llm)
        else:
            with_search = agent if system_under_test is agent else single_pass
            system = with_search(FakeRetriever(articles), articles, llm)
        outcome = system.run(DATELESS)

        assert outcome.answer is not None
        assert outcome.answer.action == "ask"
        assert transport.stages() == ["dates"]


def test_a_referenced_article_is_fetched_as_of_the_date(tmp_path):
    system, retriever, transport = build(
        tmp_path,
        {
            "plan": [plan()],
            "evidence": [
                evidence(False, "P1", articles=("art. 719",), query="droit d'enregistrement"),
                evidence(True, "P1"),
            ],
            "answer": [answer(("P1", "2012-03-01", "OLD719"))],
        },
    )
    system.run(QUESTION)

    final = transport.sent[-1].prompt
    assert "3 % du prix" in final
    assert "5 % du prix" not in final
    assert retriever.calls[-1][0] == "droit d'enregistrement"


def test_a_comparison_searches_both_dates(tmp_path):
    system, retriever, _ = build(
        tmp_path,
        {
            "plan": [plan()],
            "evidence": [evidence(True, "P1", "P2")],
            "answer": [answer(("P1", "2012-03-01", "OLD900"), ("P2", "2016-03-01", "NEW900"))],
        },
    )
    outcome = system.run(COMPARE)

    assert [str(on) for _, on in retriever.calls] == ["2012-03-01", "2016-03-01"]
    assert outcome.answer is not None
    assert len(outcome.answer.claims) == 2


def test_single_pass_and_agent_send_the_same_answer_prompt(tmp_path):
    requests = []
    for system_under_test, replies in (
        (single_pass, {"answer": [RIGHT]}),
        (agent, {"plan": [plan()], "evidence": [evidence(True, "P2")], "answer": [RIGHT]}),
    ):
        directory = tmp_path / system_under_test.__name__
        directory.mkdir()
        system, _, transport = build(directory, replies, system=system_under_test)
        system.run(QUESTION)
        requests.append(transport.sent[-1])

    assert requests[0].key() == requests[1].key()


def test_single_pass_shows_the_draft_without_verifying(tmp_path):
    system, _, _ = build(tmp_path, {"answer": [WRONG]}, system=single_pass)
    outcome = system.run(QUESTION)

    assert outcome.answer is not None
    assert outcome.answer.action == "answer"
    assert outcome.violations == ()


def test_a_model_failure_shows_nothing(tmp_path):
    system, _, _ = build(tmp_path, {"plan": ["not json", "not json"]})
    outcome = system.run(QUESTION)

    assert outcome.answer is None
    assert outcome.stopped_by is None


def test_the_same_recorded_replies_give_the_same_outcome(tmp_path):
    system, _, _ = build(
        tmp_path,
        {"plan": [plan("x")], "evidence": [evidence(True, "P1")], "answer": [RIGHT]},
    )
    # The times, and whether a call came from the record, are what a replay changes.
    run = {"latency_ms", "wall_ms", "replayed_calls"}
    timing = {**dict.fromkeys(run, True), "steps": {"__all__": run}}

    first, second = system.run(QUESTION), system.run(QUESTION)

    assert first.model_dump(exclude=timing) == second.model_dump(exclude=timing)


def test_closed_book_resolves_the_version_from_the_article_number(tmp_path):
    claim = {
        "code": "CGI",
        "article": "900",
        "on": "2012-03-01",
        "subject": "taux",
        "condition": "",
        "value": "12",
        "unit": "%",
        "quote": "Le taux de la taxe sur les jardins est fixé à 12 %",
    }
    unknown = claim | {"article": "12345"}
    articles = Articles()
    reply = {"action": "answer", "claims": [claim, unknown], "reason": ""}
    llm = scripted_llm(Scripted({"closed_book": [reply]}), tmp_path)

    outcome = closed_book(articles, llm).run(QUESTION)

    assert outcome.answer is not None
    assert outcome.answer.claims[0].version_id == "OLD900"
    assert articles.version(outcome.answer.claims[1].version_id) is None
    assert outcome.hits == ()


def test_lacking_evidence_without_a_new_query_never_reaches_the_answer(tmp_path):
    lacking = [evidence(False)] * 3
    system, _, transport = build(tmp_path, {"plan": [plan()], "evidence": lacking})
    outcome = system.run(QUESTION)

    assert outcome.answer is not None
    assert outcome.answer.action == "refuse"
    assert "answer" not in transport.stages()


def test_hits_say_for_which_date_and_how_each_passage_was_found(tmp_path):
    system, _, _ = build(
        tmp_path,
        {
            "plan": [plan(articles=("719",))],
            "evidence": [evidence(True, "P1")],
            "answer": [answer(("P1", "2012-03-01", "OLD719"), ("P2", "2016-03-01", "NEW719"))],
        },
    )

    hits = system.run(COMPARE).hits

    looked_up = [h for h in hits if h.origin == "lookup"]
    assert [(h.version_id, str(h.on), h.score) for h in looked_up] == [
        ("OLD719", "2012-03-01", None),
        ("NEW719", "2016-03-01", None),
    ]
    searched = [h for h in hits if h.origin == "search"]
    assert {str(h.on) for h in searched} == {"2012-03-01", "2016-03-01"}
    assert all(h.score is not None for h in searched)


def test_an_unreadable_date_is_an_answer_not_shown_rather_than_a_question_back(tmp_path):
    for name in ("agent", "single_pass", "closed_book"):
        directory = tmp_path / name
        directory.mkdir()
        articles = Articles()
        transport = Scripted({"dates": ["not json", "not json"]})
        llm = scripted_llm(transport, directory)
        if name == "closed_book":
            system = closed_book(articles, llm)
        else:
            with_search = agent if name == "agent" else single_pass
            system = with_search(FakeRetriever(articles), articles, llm)

        outcome = system.run(DATELESS)

        assert outcome.answer is None
        assert outcome.stopped_by == "date_unreadable"
        assert transport.stages() == ["dates", "dates"]
        assert outcome.cost_nanousd > 0
        assert [step.node for step in outcome.steps] == ["resolve_date"]


def test_the_draft_reads_what_the_evidence_step_read_and_nothing_it_set_aside(tmp_path):
    # Room for one passage: the first round shows the version of 900 and rejects it.
    refusal = {"action": "refuse", "claims": [], "reason": "rien"}
    system, _, transport = build(
        tmp_path,
        {
            "plan": [plan()],
            "evidence": [evidence(False, query="autre recherche"), evidence(True)],
            "answer": [refusal],
        },
        passages=1,
    )
    outcome = system.run(QUESTION)

    steps = {
        step.node: step.detail["passages"] for step in outcome.steps if "passages" in step.detail
    }
    rounds = [s.detail["passages"] for s in outcome.steps if s.node == "judge_evidence"]
    assert steps["answer"] == rounds[-1]
    assert "OLD900" in json.dumps(rounds[0])
    assert "OLD900" not in json.dumps(steps["answer"])
    (drafted,) = [r for r in transport.sent if r.stage == "answer"]
    old = Articles().version("OLD900")
    assert old is not None
    assert old.text not in drafted.prompt


LATER = "Comparez le taux de la taxe sur les jardins au 1er mars 2012 et au 1er mars 2040."


@pytest.mark.parametrize("system_under_test", [agent, single_pass])
def test_a_comparison_past_the_horizon_is_refused_without_search_or_answer(
    tmp_path, system_under_test
):
    system, retriever, transport = build(
        tmp_path, {}, system=system_under_test, today=date(2026, 12, 27)
    )

    outcome = system.run(LATER)

    assert outcome.answer is not None
    assert (outcome.answer.action, outcome.answer.reason) == ("refuse", FUTURE_SEVERAL_REASON)
    assert outcome.as_of.kind == "future"
    assert len(outcome.as_of.dates) == 2
    assert not retriever.calls
    assert not transport.sent


def test_a_replayed_call_shows_in_the_trace_beside_the_time_that_passed(tmp_path):
    class Slow(Scripted):
        def send(self, request, *, timeout):
            time.sleep(0.3)
            return super().send(request, timeout=timeout)

    articles = Articles()
    transport = Slow({"answer": [RIGHT]})
    system = single_pass(FakeRetriever(articles), articles, scripted_llm(transport, tmp_path))
    first = system.run(QUESTION)
    again = system.run(QUESTION)

    (live,) = [step for step in first.steps if step.node == "answer"]
    (replayed,) = [step for step in again.steps if step.node == "answer"]
    assert (live.replayed_calls, replayed.replayed_calls) == (0, 1)
    assert replayed.latency_ms >= 300
    assert replayed.wall_ms is not None
    assert replayed.wall_ms < 150
    assert live.wall_ms is not None
    assert live.wall_ms >= 300
    assert (again.replayed_calls, again.wall_ms) == (1, sum(s.wall_ms or 0 for s in again.steps))


def test_a_record_from_before_the_wall_clock_still_loads():
    step = {"node": "answer", "summary": "", "detail": {}, "cost_nanousd": 0, "latency_ms": 7}
    old = {
        "question": "?",
        "as_of": {
            "kind": "missing",
            "dates": [],
            "evidence": [],
            "confidence": 0,
            "source": "parser",
        },
        "answer": None,
        "violations": [],
        "hits": [],
        "steps": [step],
        "cost_nanousd": 0,
        "latency_ms": 7,
        "stopped_by": None,
    }

    loaded = Outcome.model_validate(old)

    assert (loaded.wall_ms, loaded.replayed_calls) == (None, 0)
    assert (loaded.steps[0].wall_ms, loaded.steps[0].replayed_calls) == (None, 0)

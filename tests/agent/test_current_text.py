import json
from datetime import date
from typing import cast

import pytest
from agent_fakes import Articles, FakeRetriever, Scripted, scripted_llm
from pydantic import ValidationError
from test_evaluate import Gate, case, git

from millesime.agent import evaluate
from millesime.agent.confirmatory import Configuration, run_id, write_confirmatory
from millesime.agent.current_text import CurrentText, CurrentTextTold
from millesime.agent.evaluate import configuration, load_cases, parse_arguments, projection
from millesime.answer.answerer import ASK_REASON, FUTURE_REASON
from millesime.answer.prompt import SYSTEM, UNDATED_SYSTEM
from millesime.evals.confirmatory import add_listed
from millesime.store.query import Store

TODAY = date(2026, 8, 5)
PAST = "Quel était le taux de la taxe sur les jardins au 1er mars 2009 ?"
UNDATED_REPLY = {
    "action": "answer",
    "claims": [
        {
            "passage": "P1",
            "subject": "taux",
            "condition": "",
            "value": "15",
            "unit": "%",
            "quote": "15 %",
        }
    ],
    "reason": "",
}


def build(kind, tmp_path, replies):
    articles = Articles()
    retriever = FakeRetriever(articles)
    transport = Scripted(replies)
    system = kind(retriever, articles, scripted_llm(transport, tmp_path), today=TODAY)
    return system, retriever, transport


def test_ordinary_rag_searches_todays_text_for_a_past_date_and_says_no_date(tmp_path):
    system, retriever, transport = build(CurrentText, tmp_path, {"answer": [UNDATED_REPLY]})

    outcome = system.run(PAST)

    assert system.name == "current_text"
    assert retriever.calls == [(PAST, TODAY)]
    [request] = transport.sent
    assert request.system == UNDATED_SYSTEM
    assert "2009-03-01" not in request.prompt.replace(PAST, "")
    assert "en_vigueur" not in request.prompt
    assert "2026-08-05" not in request.prompt
    assert outcome.answer is not None
    assert [(c.on, c.version_id) for c in outcome.answer.claims] == [(TODAY, "NEW900")]


def test_the_told_arm_shows_that_todays_text_is_not_of_the_day_asked(tmp_path):
    reply = {"action": "refuse", "claims": [], "reason": "non"}
    system, retriever, transport = build(CurrentTextTold, tmp_path, {"answer": [reply]})

    outcome = system.run(PAST)

    assert system.name == "current_text_told"
    assert retriever.calls == [(PAST, TODAY)]
    [request] = transport.sent
    assert request.system == SYSTEM
    assert request.prompt.startswith(f"Question : {PAST}\n\nDates demandées : 2009-03-01\n\n")
    # The version in force today began in 2015: it is marked as applying on no asked date.
    assert 'article="900" en_vigueur="">' in request.prompt
    assert request.prompt.endswith(
        "\n\nLes passages ci-dessus sont les textes en vigueur le 2026-08-05, "
        "quelle que soit la date demandée."
    )
    assert outcome.as_of.dates == (date(2009, 3, 1),)
    assert {(h.on, h.version_id) for h in outcome.hits} >= {(TODAY, "NEW900")}


def test_the_told_arm_marks_the_dates_on_which_todays_text_already_applied(tmp_path):
    question = "Comparez le taux de la taxe sur les jardins au 1er mars 2009 et au 1er mars 2020."
    reply = {"action": "refuse", "claims": [], "reason": "non"}
    system, retriever, transport = build(CurrentTextTold, tmp_path, {"answer": [reply]})

    system.run(question)

    assert retriever.calls == [(question, TODAY)]
    [request] = transport.sent
    assert "Dates demandées : 2009-03-01, 2020-03-01" in request.prompt
    assert 'article="900" en_vigueur="2020-03-01">' in request.prompt
    # Article 901 has had one text since 2000.
    assert 'article="901" en_vigueur="2009-03-01, 2020-03-01">' in request.prompt


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("Quel était le taux de la taxe sur les jardins à l'époque ?", ASK_REASON),
        ("Quel sera le taux de la taxe sur les jardins au 1er mars 2031 ?", FUTURE_REASON),
    ],
)
def test_the_told_arm_replies_as_our_systems_do_without_a_usable_date(tmp_path, question, reason):
    no_date = {"operation": "la taxe", "mentions": []}
    system, retriever, transport = build(CurrentTextTold, tmp_path, {"dates": [no_date]})

    outcome = system.run(question)

    assert retriever.calls == []
    assert "answer" not in transport.stages()
    assert outcome.answer is not None
    assert outcome.answer.reason == reason


def options(system: str, *more: str):
    return parse_arguments(["--system", system, *more])


@pytest.mark.parametrize("system", ["current_text", "current_text_told"])
def test_an_exploratory_arm_is_listed_with_its_mark(tmp_path, system):
    listed = configuration(options(system), root=tmp_path)
    write_confirmatory(listed, root=tmp_path)

    [entry] = json.loads((tmp_path / "data" / "confirmatory.json").read_text())["configurations"]
    assert entry["exploratory"] is True
    assert (entry["retriever"], entry["passages"], entry["depth"]) == ("hybrid+rerank", 8, 20)
    assert (entry["max_calls"], entry["cost_limit_usd"], entry["gate"]) == (None, None, None)
    assert Configuration.model_validate(entry) == listed
    with pytest.raises(ValidationError, match="exploratory"):
        Configuration.model_validate(entry | {"exploratory": False})


@pytest.mark.parametrize("system", ["single_pass", "agent", "closed_book"])
def test_a_registered_arm_is_written_as_before(tmp_path, system):
    listed = configuration(options(system), root=tmp_path)

    assert "exploratory" not in listed.model_dump(mode="json")
    assert listed.prompts_hash == evaluate._prompts_hash()
    with pytest.raises(ValidationError, match="exploratory"):
        Configuration.model_validate(listed.model_dump() | {"exploratory": True})


def test_the_sentence_told_to_the_model_is_part_of_the_configuration(tmp_path):
    plain = configuration(options("current_text"), root=tmp_path)
    told = configuration(options("current_text_told"), root=tmp_path)

    assert plain.prompts_hash == evaluate._prompts_hash()
    assert told.prompts_hash != plain.prompts_hash


@pytest.mark.parametrize(
    ("system", "kind"), [("current_text", CurrentText), ("current_text_told", CurrentTextTold)]
)
def test_the_command_line_builds_the_arm_it_names(tmp_path, system, kind):
    articles = Articles()
    llm = scripted_llm(Scripted({}), tmp_path)

    store = cast(Store, articles)

    built = evaluate._system(options(system), FakeRetriever(articles), store, llm)

    assert type(built) is kind


@pytest.mark.parametrize("system", ["current_text", "current_text_told"])
def test_the_projected_cost_searches_todays_text(system):
    articles = Articles()
    retriever = FakeRetriever(articles)

    projected = projection(system, [case()], retriever, articles, today=TODAY)

    assert {on for _, on in retriever.calls} == {TODAY}
    assert 0 < projected.expected_nanousd <= projected.bound_nanousd


@pytest.mark.parametrize("system", ["current_text", "current_text_told"])
def test_an_exploratory_arm_runs_on_test_once_it_is_listed(tmp_path, system):
    bench = tmp_path / "data" / "bench"
    bench.mkdir(parents=True)
    (bench / "test.jsonl").write_text(f"{case().model_dump_json()}\n")
    git(tmp_path, "init", "-q")
    for gated in ("agent", "single_pass"):
        add_listed("gates", Gate(system=gated, version=f"g-{gated}"), root=tmp_path)
    arguments = options(system, "--split", "test", "--reason", "comparison")
    listed = configuration(arguments, root=tmp_path)
    write_confirmatory(listed, root=tmp_path)
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "listed")

    assert load_cases(arguments, root=tmp_path) == [case()]
    assert run_id(listed, "test", "m").endswith(f"-test-{system}-{listed.digest}")

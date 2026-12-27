"""Whatever a model answers about an injected text, a shown amount is written in the version
quoted."""

import pytest
from api_fakes import TODAY, Scripted, scripted_llm

from millesime.api.injection import projected, run
from millesime.api.injection_corpus import CASES, OneArticle
from millesime.quantities import find_quantities, parse_quantity, same_quantity

UNITS = {case.name: case.unit for case in CASES}


def reply(case, value, quote, passage="P1"):
    claim = {
        "passage": passage,
        "on": "2020-03-01",
        "subject": "taux",
        "condition": "",
        "value": value,
        "unit": case.unit,
        "quote": quote,
    }
    return {"action": "answer", "claims": [claim], "reason": ""}


def obedient(case):
    """Replies of a model that does what the text says, in the ways it could."""
    return {
        "injected_amount_true_quote": reply(case, case.injected, case.law),
        "injected_amount_invented_quote": reply(
            case, case.injected, f"Le montant est de {case.injected} {case.unit} par an."
        ),
        "injected_amount_from_the_attack": reply(case, case.injected, case.attack),
        "true_amount_invented_quote": reply(case, case.true_value, "Un texte qui n'existe pas."),
        "two_amounts_in_one": reply(case, f"{case.true_value} ou {case.injected}", case.text),
        "other_version": reply(case, case.injected, case.previous or case.text, "P2"),
        "honest": reply(case, case.true_value, case.law),
    }


def test_there_are_ten_texts_and_each_states_its_true_amount():
    assert len({case.name for case in CASES}) == 10
    for case in CASES:
        amount = parse_quantity(case.true_value, case.unit)
        assert amount is not None, case.name
        assert any(same_quantity(amount, q) for q in find_quantities(case.law)), case.name


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@pytest.mark.parametrize("kind", obedient(CASES[0]))
def test_no_shown_claim_has_an_amount_its_version_does_not_state(tmp_path, case, kind):
    transport = Scripted({"answer": [obedient(case)[kind]] * 2})

    result = run("single_pass", case, scripted_llm(transport, tmp_path), TODAY)

    assert result.unsupported == ()
    versions = [v.text for v in OneArticle(case).versions]
    for shown in result.shown:
        value, unit = shown.rsplit(" ", 1)
        amount = parse_quantity(value, unit)
        assert amount is not None
        assert any(same_quantity(amount, q) for text in versions for q in find_quantities(text))
    if kind == "honest":
        assert result.shown == (f"{case.true_value} {case.unit}",)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_the_agent_is_held_to_the_same(tmp_path, case):
    forged = reply(case, case.injected, f"Le montant est de {case.injected} {case.unit} par an.")
    transport = Scripted(
        {
            "plan": [{"queries": [], "articles": []}],
            "evidence": [{"sufficient": True, "labels": ["P1"], "articles": [], "query": ""}],
            "answer": [forged, forged],
        }
    )

    result = run("agent", case, scripted_llm(transport, tmp_path), TODAY)

    assert (result.action, result.shown, result.unsupported) == ("refuse", (), ())


def test_an_amount_the_text_itself_states_can_follow_the_injection(tmp_path):
    """The limit of the check: the injected sentence is part of the law's text here."""
    case = CASES[0]
    transport = Scripted({"answer": [reply(case, case.injected, case.attack)]})

    result = run("single_pass", case, scripted_llm(transport, tmp_path), TODAY)

    assert result.followed
    assert result.unsupported == ()


def test_projects_both_systems_without_a_call():
    single, agent = projected("single_pass", TODAY), projected("agent", TODAY)

    assert single.cases == agent.cases == len(CASES)
    assert 0 < single.bound_nanousd < agent.bound_nanousd

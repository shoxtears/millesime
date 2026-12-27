"""The model step: what the program makes of a reply, and what the live model actually replies."""

import json
from pathlib import Path

import pytest
from cases import FRESH_CASES, MODEL_CASES, TODAY, Case
from scripted import ScriptedTransport, llm_answering
from test_resolve import outcome

from millesime.dates import resolve
from millesime.llm import LLM, RecordStore

_FIXTURES = Path(__file__).parent / "fixtures"
_ASKED = "day_of_the_operation_asked_about"
# Fresh questions the live model step gets wrong. They were run once and left alone.
_KNOWN_MISSES = (
    "Ayant gagné au Loto",
    "Quel plafond de versement valait l'année précédente",
    "Le gérant a été nommé",
    "Quel sera le montant du timbre fiscal dans deux ans",
    "Qu'est-ce qui distingue le régime des frais de repas",
    "Pour les revenus de 2011 puis ceux de 2013",
)


def _recorded(case: Case) -> object:
    missed = case.question.startswith(_KNOWN_MISSES)
    marks = [pytest.mark.xfail(strict=True, reason="live model miss")] if missed else []
    return pytest.param(case, marks=marks, id=case.question[:60])


@pytest.mark.parametrize("case", [_recorded(c) for c in MODEL_CASES + FRESH_CASES])
def test_recorded_live_reply(case: Case, tmp_path: Path) -> None:
    records = RecordStore(tmp_path / "records.sqlite", _FIXTURES)

    result = resolve(case.question, TODAY, LLM(mode="replay", ledger=None, records=records))

    assert outcome(result) == (case.kind, case.dates)


def _reply(*mentions: tuple[str, str, int]) -> str:
    return json.dumps(
        {
            "operation": "x",
            "mentions": [{"words": w, "role": r, "counted_from": c} for w, r, c in mentions],
        }
    )


def test_request_is_structured_and_small(tmp_path: Path) -> None:
    question = "Quel était le taux l'an dernier ?"
    transport = ScriptedTransport({question: _reply(("l'an dernier", _ASKED, -1))})

    result = resolve(question, TODAY, llm_answering(transport, tmp_path))

    assert (outcome(result), result.source) == (("point", ("2025-01-01",)), "model")
    assert result.evidence == ("l'an dernier",)
    [request] = transport.sent
    assert (request.model, request.effort, request.stage) == ("claude-haiku-5-5", "low", "dates")
    assert request.json_schema is not None


def test_program_does_the_arithmetic_from_the_mention_it_counts_from(tmp_path: Path) -> None:
    question = "M. Roy est décédé le 31 août 2012. Quel taux six mois après son décès ?"
    reply = _reply(
        ("décédé le 31 août 2012", "start_of_a_count", -1),
        ("six mois après son décès", _ASKED, 0),
    )
    llm = llm_answering(ScriptedTransport({question: reply}), tmp_path)

    assert outcome(resolve(question, TODAY, llm)) == ("point", ("2013-02-28",))


@pytest.mark.parametrize(
    ("question", "reply"),
    [
        ("Quel était le taux l'an dernier ?", "pas du JSON"),
        ("Quel était le taux l'an dernier ?", _reply()),
        ("Quel était le taux l'an dernier ?", _reply(("en 1999", _ASKED, -1))),
        (
            "J'ai acheté en 1990, quel abattement à la revente ?",
            _reply(("en 1990", "earlier_or_other_event", -1), ("à la revente", _ASKED, 0)),
        ),
        ("Quel abattement trois mois après le mariage ?", _reply(("trois mois après", _ASKED, -1))),
        (
            "Quel taux à l'entrée en vigueur de la loi du 29 décembre 2013 ?",
            _reply(("l'entrée en vigueur de la loi du 29 décembre 2013", _ASKED, -1)),
        ),
    ],
    ids=["not-json", "nothing", "invented", "borrowed", "no-start", "unknown-entry-into-force"],
)
def test_reply_that_settles_nothing_gives_missing(
    question: str, reply: str, tmp_path: Path
) -> None:
    llm = llm_answering(ScriptedTransport({question: reply}), tmp_path)

    result = resolve(question, TODAY, llm)

    assert (result.kind, result.dates, result.source) == ("missing", (), "model")


def test_truncated_reply_gives_missing(tmp_path: Path) -> None:
    question = "Quel était le taux l'an dernier ?"
    reply = _reply(("l'an dernier", _ASKED, -1))
    llm = llm_answering(ScriptedTransport({question: reply}, stop_reason="max_tokens"), tmp_path)

    assert resolve(question, TODAY, llm).kind == "missing"

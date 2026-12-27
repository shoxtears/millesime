from datetime import date

from answer_fakes import NEW, NEW_LINES, OLD, OLD_LINES, Corpus, version

from millesime.answer.rendering import render
from millesime.schema import Answer, Claim


def claim(**changes: object) -> Claim:
    values: dict[str, object] = {
        "on": date(2012, 1, 1),
        "version_id": OLD,
        "subject": "taux de la taxe",
        "condition": "pour les jardins",
        "value": "12",
        "unit": "%",
        "quote": OLD_LINES[0],
    }
    return Claim.model_validate(values | changes)


def test_a_claim_states_article_code_validity_and_quote():
    text = render(Answer(action="answer", claims=(claim(),)), Corpus())

    assert "Au 1er janvier 2012" in text
    assert "taux de la taxe, pour les jardins : 12 %" in text
    assert "article 900 (CGI)" in text
    assert "en vigueur du 1er janvier 2010 au 31 décembre 2014" in text
    assert f"« {OLD_LINES[0]} »" in text


def test_an_open_version_and_a_value_that_carries_its_unit():
    second = claim(
        on=date(2017, 1, 1),
        version_id=NEW,
        condition="",
        value="33 1/3 %",
        quote=NEW_LINES[0],
    )

    text = render(Answer(action="answer", claims=(second,)), Corpus())

    assert "taux de la taxe : 33 1/3 %." in text
    assert "en vigueur depuis le 1er janvier 2015" in text


def test_a_limiting_nota_is_shown_with_the_answer():
    nota = "Ces dispositions s'appliquent à compter du 1er janvier 2011."
    corpus = Corpus(version(OLD, OLD_LINES, date(2010, 1, 1), None, nota=nota))

    assert nota in render(Answer(action="answer", claims=(claim(),)), corpus)


def test_ask_and_refuse_give_the_reason():
    assert "Précisez la date." in render(Answer(action="ask", reason="Précisez la date."), Corpus())
    assert "Hors corpus." in render(Answer(action="refuse", reason="Hors corpus."), Corpus())

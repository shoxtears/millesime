"""Whether an amount stands in a version: the safe answer wherever there is a doubt."""

from datetime import date
from decimal import Decimal

import pytest

from millesime.answer.standing import Stand, standing
from millesime.store.query import ArticleVersion

ON = date(2012, 3, 1)


class Held:
    """A store with one article, `A`, or none."""

    def __init__(self, text: str | None, nota: str = "") -> None:
        self._found = None
        if text is not None:
            self._found = ArticleVersion(
                cid="A",
                version_id="V",
                code_id="C",
                num="1",
                version_no=Decimal(1),
                status="VIGUEUR",
                section_path="",
                body_html="".join(f"<p>{line}</p>" for line in text.split("\n")),
                body_text=text,
                nota=nota,
                valid_from=date(2000, 1, 1),
                valid_to=None,
            )

    def version(self, version_id: str) -> ArticleVersion | None:
        return self._found

    def in_force(self, cid: str, on: date) -> ArticleVersion | None:
        return self._found


def result(text: str, value: str, unit: str, nota: str = "") -> Stand:
    return standing(Held(text, nota), "A", ON, value, unit).result


@pytest.mark.parametrize(
    ("text", "value", "unit"),
    [
        ("Le taux est de 7 p. 100.", "7 %", "%"),
        ("Le taux est de 7 %.", "7 p. 100", "%"),
        ("Le seuil est de 350 000 francs.", "350 000", "F"),
        ("Le seuil est de 350\u00a0000 F.", "350000", "francs"),
        ("Les taux sont de 60 % et 40 %.", "40", "%"),
    ],
)
def test_an_amount_written_another_way_is_stated(text, value, unit):
    assert result(text, value, unit) is Stand.STATED


def test_an_amount_only_in_the_nota_is_stated():
    nota = "Le seuil est porté à 500 euros."
    assert result("Le seuil est fixé par décret.", "500", "€", nota) is Stand.STATED


@pytest.mark.parametrize(
    ("text", "value", "unit"),
    [
        ("Seuil en euros : 127 677", "127 677", "€"),
        # Two cells that read as one number once their lines are joined.
        ("Taux en %\n50\n100", "50", "%"),
        ("Seuils en millions d'euros : 10", "10 millions", "€"),
        ("En milliers d'euros : 1 500", "1 500 000", "€"),
        # The number of a paragraph proves nothing either way.
        ("5° Les taux sont de 10 % et 69 %.", "5", "%"),
    ],
)
def test_a_bare_number_leaves_a_doubt(text, value, unit):
    assert result(text, value, unit) is Stand.UNREADABLE


@pytest.mark.parametrize(
    ("text", "value", "unit"),
    [
        ("Le seuil est de 101 300 euros.", "127 677", "€"),
        ("Le seuil est de 1 300 000 €.", "300 000", "€"),
        # Another unit is another amount.
        ("Le seuil est de 500 francs.", "500", "€"),
    ],
)
def test_an_amount_the_text_does_not_hold_is_not_stated(text, value, unit):
    assert result(text, value, unit) is Stand.NOT_STATED


def test_a_number_spelled_with_thousands_leaves_a_doubt():
    assert result("Le seuil est de deux mille francs.", "2 000", "F") is Stand.UNREADABLE
    assert result("Le taux est de 5 pour mille.", "2 000", "F") is Stand.NOT_STATED


def test_says_which_version_it_looked_at():
    seen = standing(Held("Le taux est de 7 %."), "A", ON, "7", "%")
    assert seen.version is not None
    assert seen.version.version_id == "V"


def test_an_article_without_a_version_that_day():
    seen = standing(Held(None), "A", ON, "7", "%")
    assert (seen.result, seen.version) == (Stand.NO_VERSION, None)


def test_an_amount_that_cannot_be_read():
    assert result("Le taux est de 7 %.", "un taux variable", "%") is Stand.UNREADABLE


def test_the_mark_of_a_footnote_is_no_rate():
    text = "Les frais de dépôt (5). Le taux est de 50 p. 100.\n(5) Les dépenses visées."
    assert result(text, "5", "%") is Stand.NOT_STATED


@pytest.mark.parametrize(
    ("text", "value", "unit"),
    [
        ("Exonérés à concurrence de la moitié de leur valeur.", "50", "%"),
        ("Une réduction égale au quart du coût de revient.", "25", "%"),
        ("Les trois quarts du montant.", "75", "%"),
        ("Les deux tiers du montant.", "66,67", "%"),
        ("Un abattement de 1/5 du montant.", "20", "%"),
        ("Le taux est de 5 pour mille.", "0,5", "%"),
        ("Un engagement de 36 mois.", "3", "ans"),
        ("Le seuil est de 1 000 000 F.", "152 449", "€"),
    ],
)
def test_an_amount_the_text_may_say_otherwise_leaves_a_doubt(text, value, unit):
    assert result(text, value, unit) is Stand.UNREADABLE


def test_a_part_in_words_hides_no_other_rate():
    assert result("La moitié du montant, au taux de 10 %.", "33", "%") is Stand.NOT_STATED

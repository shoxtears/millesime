from datetime import date
from decimal import Decimal

import pytest

from millesime.article_text import article_text
from millesime.challenge import patterns
from millesime.data.corpus import RawVersion
from millesime.quantities import Unit

CGI = "LEGITEXT000006069577"


def version(*lines: str) -> RawVersion:
    return RawVersion(
        version_id="a-1",
        cid="a",
        num="12",
        status="VIGUEUR",
        html="".join(f"<p>{line}</p>" for line in lines),
        text=" ".join(lines),
        nota="",
        start=date(2010, 1, 1),
        end=date(2999, 1, 1),
        version_no=Decimal(1),
        code_id=CGI,
        section_path="",
    )


def read(*lines):
    found = version(*lines)
    text = article_text(found.html, found.text)
    return text, patterns.sentences(found, text)


def test_sentences_keep_an_article_reference_whole():
    text, cut = read("Voir l'art. 5 et L. 169 du livre. Le taux est de 3 %.")

    assert [text[s.start : s.end] for s in cut] == [
        "Voir l'art. 5 et L. 169 du livre.",
        "Le taux est de 3 %.",
    ]


@pytest.mark.parametrize(
    "sentence",
    [
        "A compter du 1er janvier 2012, le taux est de 3 %.",
        "Pour les plans ouverts à compter du 1er janvier 2012, le taux est de 3 %.",
        "Au titre de l'année 2013, le montant est de 500 euros.",
    ],
)
def test_a_date_of_application_other_than_the_start_is_found(sentence):
    text, cut = read(sentence)

    assert len(list(patterns.application_dates(text, cut, date(2010, 1, 1)))) == 1


@pytest.mark.parametrize(
    "sentence",
    [
        # The date of the version itself.
        "A compter du 1er janvier 2010, le taux est de 3 %.",
        # Long past when the version starts, and no second regime.
        "A compter du 1er janvier 1995, le taux est de 3 %.",
        # No amount depends on it.
        "Les plans ouverts à compter du 1er janvier 2012 sont déclarés.",
    ],
)
def test_a_date_that_sets_no_trap_is_left(sentence):
    text, cut = read(sentence)

    assert not list(patterns.application_dates(text, cut, date(2010, 1, 1)))


def test_an_exception_needs_the_general_amount_before_it():
    text, cut = read("Le taux est de 10 %.", "Toutefois, il est réduit à 5 % pour les livres.")

    (found,) = patterns.exceptions(text, cut)

    assert text[found.start : found.end] == text


@pytest.mark.parametrize(
    "lines",
    [
        ("Toutefois, il est réduit à 5 % pour les livres.",),
        ("Le délai est de 3 ans.", "Toutefois, le taux est de 5 %."),
        ("Le taux est de 5 %.", "Toutefois, le taux de 5 % ne change pas."),
    ],
)
def test_no_exception_without_a_second_amount_of_the_unit(lines):
    text, cut = read(*lines)

    assert not list(patterns.exceptions(text, cut))


def test_a_reference_says_which_article_and_which_unit():
    text, cut = read("La déduction est admise dans la limite prévue à l'article 199 terdecies-0 A.")

    (found,) = patterns.references(text, cut)

    assert (found.num, found.code) == ("199 terdecies-0 A", "")
    assert Unit.EUR in found.units


@pytest.mark.parametrize(
    "tail", [" du code de la sécurité sociale", " de la loi du 3 mai 2001", " du même code"]
)
def test_a_reference_outside_the_corpus_is_left(tail):
    text, cut = read(f"Dans la limite du plafond mentionné à l'article 12{tail}.")

    assert not list(patterns.references(text, cut))


def test_a_reference_to_something_else_than_the_amount_is_left():
    text, cut = read("Lorsque le montant de la taxe mentionnée à l'article 12 est inférieur à 3 €.")

    assert not list(patterns.references(text, cut))


def test_a_threshold_is_not_the_amount_of_an_exception():
    text, cut = read(
        "Le taux est de 10 %.",
        "Toutefois, il ne s'applique pas si la part détenue est supérieure à 20 %.",
    )

    assert not list(patterns.exceptions(text, cut))


def test_a_reference_is_left_when_the_sentence_already_gives_the_amount():
    text, cut = read("La déclaration est faite dans le délai d'un mois prévu à l'article 635.")

    assert not list(patterns.references(text, cut))


def test_a_past_date_counts_when_it_splits_two_regimes():
    text, cut = read(
        "Pour les plans ouverts avant le 1er mars 2005, le taux est de 5 %.",
        "Pour les plans ouverts à compter du 1er mars 2007, le taux est de 3 %.",
    )

    assert len(list(patterns.application_dates(text, cut, date(2010, 1, 1)))) == 2

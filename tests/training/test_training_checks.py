import pytest
from training.checks import problems

CHUNK = (
    "Section I\nLes entreprises qui emploient moins de vingt salariés bénéficient d'un "
    "abattement de 30 % sur la fraction des bénéfices réinvestie dans l'année."
)


def test_a_question_in_own_words_passes():
    question = "Quel rabais pour une petite société qui replace ses gains ?"
    assert problems(question, CHUNK, "199 decies H") == []


@pytest.mark.parametrize(
    "question",
    [
        "Que dit l'article 81 sur les primes ?",
        "Que prévoit l'art. L. 16 pour le contrôle ?",
        "Réduction au titre du 199 decies H ?",
        "Abattement du L16 B ?",
        "Que change le 1679 A ?",
    ],
)
def test_an_article_number_is_refused(question):
    num = "1679 A" if "1679" in question else "199 decies H"
    assert "article_number" in problems(question, CHUNK, num)


@pytest.mark.parametrize(
    "question",
    [
        "Quel abattement en 2012 ?",
        "Quel abattement au 31 décembre ?",
        "Abattement applicable le 03/04/11 ?",
    ],
)
def test_a_date_is_refused(question):
    assert "date" in problems(question, CHUNK, "5")


def test_an_amount_of_money_is_not_a_year():
    assert problems("Que payer sur 2000 euros de prime ?", CHUNK, "5") == []


def test_seven_words_copied_in_a_row_are_refused_and_six_are_not():
    six = "Que doivent des entreprises qui emploient moins de vingt ?"
    seven = "Les entreprises qui emploient moins de vingt salariés ?"
    assert problems(six, CHUNK, "5") == []
    assert "copied" in problems(seven, CHUNK, "5")


def test_an_empty_question_is_refused():
    assert "empty" in problems("  ", CHUNK, "5")

"""One number, several articles in force on a day; and the check of a claim. Without a database."""

from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from millesime.answer.standing import Stand
from millesime.api.law import (
    Ambiguous,
    NoArticle,
    judge_claim,
    judge_written_claim,
    numbered,
    split_amount,
)
from millesime.store.query import ArticleVersion

HORIZON = date(2026, 8, 5)
ON = date(1980, 1, 1)
LINE = "La limite de la déduction est fixée à 101 300 F par an."
FIRST = ArticleVersion(
    cid="CID-A",
    version_id="A1",
    code_id="CGI",
    num="975",
    version_no=Decimal(1),
    status="MODIFIE",
    section_path="Titre A",
    body_html="",
    body_text=LINE,
    nota="",
    valid_from=date(1979, 7, 1),
    valid_to=date(1990, 1, 1),
)
SECOND = replace(
    FIRST, cid="CID-B", version_id="B1", section_path="Titre B", body_text="Un autre texte."
)


class Store:
    def __init__(self, *versions: ArticleVersion) -> None:
        self.versions = versions

    def version(self, version_id: str) -> ArticleVersion | None:
        return next((v for v in self.versions if v.version_id == version_id), None)

    def in_force(self, cid: str, on: date) -> ArticleVersion | None:
        return next((v for v in self.find("975", on=on) if v.cid == cid), None)

    def find(
        self, num: str, on: date | None = None, code_id: str | None = None
    ) -> list[ArticleVersion]:
        return [
            v
            for v in self.versions
            if v.num == num
            and (on is None or (v.valid_from <= on and (v.valid_to is None or on < v.valid_to)))
        ]


def test_two_texts_under_one_number_are_not_guessed_between() -> None:
    with pytest.raises(Ambiguous) as raised:
        numbered(Store(FIRST, SECOND), "975", "CGI", ON, HORIZON)

    one, two = raised.value.candidates
    assert (one.cid, one.version_id, one.section_path) == ("CID-A", "A1", "Titre A")
    assert (two.cid, two.first_words) == ("CID-B", "Un autre texte.")
    assert two.valid_from == date(1979, 7, 1)


def test_the_article_id_chooses_and_equal_texts_are_one_answer() -> None:
    assert numbered(Store(FIRST, SECOND), "975", "CGI", ON, HORIZON, "CID-B") == SECOND
    same = replace(SECOND, body_text=LINE)
    assert numbered(Store(FIRST, same), "975", "CGI", ON, HORIZON) == FIRST
    with pytest.raises(NoArticle) as missing:
        numbered(Store(FIRST, SECOND), "975", "CGI", ON, HORIZON, "CID-Z")
    assert missing.value.reason == "unknown_article"


@pytest.mark.parametrize("amount", ["101 300 F", "101300 francs", "101 300 francs par an"])
def test_equal_writings_of_an_amount_stand(amount: str) -> None:
    found = judge_claim(Store(FIRST), "CID-A", ON, LINE, *split_amount(amount))

    assert (found.verdict, found.quote_found, found.amount) == ("stands", True, Stand.STATED)
    assert found.reason == ""


@pytest.mark.parametrize(
    ("quote", "amount", "verdict", "reason"),
    [
        ("fixée à 101 400 F", "101 300 F", "rejected", "quote"),
        ("fixée à 101 300 F", "99 000 F", "rejected", "amount is not stated"),
        ("fixée à 101 300 F", "101 300", "cannot_judge", "cannot be read"),
        ("fixée à 101 300 F", "beaucoup", "cannot_judge", "cannot be read"),
        ("un autre texte", "101 300", "rejected", "quote"),
    ],
)
def test_a_claim_that_does_not_stand(quote: str, amount: str, verdict: str, reason: str) -> None:
    found = judge_claim(Store(FIRST), "CID-A", ON, quote, *split_amount(amount))

    assert found.verdict == verdict
    assert reason in found.reason


def test_a_day_without_a_version_is_rejected() -> None:
    found = judge_claim(Store(FIRST), "CID-A", date(1995, 1, 1), "fixée", "101 300 F", "F")

    assert (found.verdict, found.version) == ("rejected", None)


THRESHOLD = (
    "La déduction est exclue lorsque le total des revenus nets d'autres sources excède "
    "101 300 euros."
)
EDITED = replace(
    FIRST,
    body_text=(
        f"{THRESHOLD}\nLe plafond est fixé à 10 700 euros.\nL'âge est de 75 ans.\n"
        "Le taux est de 10 % du prix."
    ),
    nota="Conformément à la loi, le taux de 7 % s'applique aux opérations antérieures.",
)
NOTED = "le taux de 7 % s'applique aux opérations"


@pytest.mark.parametrize(
    ("quote", "amount", "verdict", "reason"),
    [
        (THRESHOLD, "101 300 €", "stands", ""),
        ("a", "101 300 €", "cannot_judge", "too short"),
        (THRESHOLD, "10 700 €", "cannot_judge", "not in the quote"),
        (THRESHOLD, "75 ans", "cannot_judge", "not in the quote"),
        ("Le taux est de 10 % du prix.", "7 %", "cannot_judge", "editor's note (NOTA) does"),
        (NOTED, "7 %", "cannot_judge", "quote comes from the editor's note"),
        # Rejection wins over any doubt.
        ("a", "99 000 €", "rejected", "amount is not stated"),
        (NOTED, "99 %", "rejected", "amount is not stated"),
    ],
)
def test_the_quote_has_to_carry_the_amount(
    quote: str, amount: str, verdict: str, reason: str
) -> None:
    found = judge_written_claim(Store(EDITED), "CID-A", ON, quote, amount)

    assert found.verdict == verdict
    assert reason in found.reason
    assert bool(found.reason) == (verdict != "stands")


def test_a_short_quote_that_is_a_whole_line_stands() -> None:
    short = replace(FIRST, body_text="Taux : 12 %.", body_html="")

    found = judge_written_claim(Store(short), "CID-A", ON, "Taux : 12 %.", "12 %")

    assert found.verdict == "stands"


@pytest.mark.parametrize("amount", ["101,300 F", "101.300 F"])
def test_a_number_that_reads_two_ways_is_not_judged(amount: str) -> None:
    found = judge_written_claim(Store(FIRST), "CID-A", ON, "fixée à 101 300 F", amount)

    assert (found.verdict, found.amount) == ("cannot_judge", Stand.UNREADABLE)
    assert "write 101 300" in found.reason


def test_three_decimals_of_a_rate_are_decimals() -> None:
    rates = replace(FIRST, body_text="Le taux est de 0,125 % puis de 1,125 % du prix.")

    for amount in ("0,125 %", "1,125 %"):
        found = judge_written_claim(Store(rates), "CID-A", ON, rates.body_text, amount)
        assert found.verdict == "stands", amount
    # With a point the reader would take thousands.
    assert judge_written_claim(Store(rates), "CID-A", ON, "Le taux", "1.125 %").doubt

import calendar
import re
from datetime import date, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from millesime.bench.date_phrases import DatePhrase, explicit_phrase, implicit_phrases
from millesime.quantities import find_quantities, parse_quantity, same_quantity

MONTHS: list[str] = [
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
]  # fmt: skip
NUMBERS: dict[str, int] = {
    "un": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6,
    "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "onze": 11,
}  # fmt: skip
DATE = rf"(\d+)(?:er)? ({'|'.join(MONTHS)}) (\d{{4}})"
DAYS = st.dates(min_value=date(1979, 7, 16), max_value=date(2026, 8, 5))
SEEDS = st.integers(min_value=0, max_value=10**6).map(str)


def shifted(base: date, months: int) -> date:
    year, month = divmod(base.year * 12 + base.month - 1 + months, 12)
    # Fails on a day the target month lacks: such a phrase would be ambiguous.
    return date(year, month + 1, base.day)


def evaluate(text: str) -> date:
    """A second reading of the phrases, written without the generator."""
    found = re.search(DATE, text)
    if quarter := re.search(r"dernier jour du (\w+) trimestre (\d{4})", text):
        month = 3 * (["premier", "deuxième", "troisième", "quatrième"].index(quarter[1]) + 1)
        year = int(quarter[2])
        return date(year, month, calendar.monthrange(year, month)[1])
    if month_end := re.search(
        rf"dernier jour du mois (?:de |d')({'|'.join(MONTHS)}) (\d{{4}})", text
    ):
        month, year = MONTHS.index(month_end[1]) + 1, int(month_end[2])
        return date(year, month, calendar.monthrange(year, month)[1])
    assert found is not None, text
    day = date(int(found[3]), MONTHS.index(found[2]) + 1, int(found[1]))
    if "la veille du" in text:
        return day - timedelta(days=1)
    if "le lendemain du" in text:
        return day + timedelta(days=1)
    if offset := re.match(r"(\w+) (jours?|mois|ans?) (avant|après) ", text):
        count = NUMBERS.get(offset[1]) or int(offset[1])
        sign = 1 if offset[3] == "après" else -1
        if offset[2].startswith("jour"):
            return day + timedelta(days=sign * count)
        return shifted(day, sign * count * (12 if offset[2].startswith("an") else 1))
    return day


@given(day=DAYS, seed=SEEDS)
def test_phrase_evaluates_to_gold_date(day: date, seed: str) -> None:
    for phrase in (explicit_phrase(day, seed), *implicit_phrases(day, seed)):
        assert phrase.date == day
        assert evaluate(phrase.text) == day, phrase.text


def test_every_kind_of_implicit_date_is_produced() -> None:
    days = [date(1998, 3, 31), date(2003, 6, 30), date(2012, 3, 3), date(1994, 6, 30)]
    kinds = {p.kind for day in days for n in range(40) for p in implicit_phrases(day, str(n))}

    assert kinds == {"event", "offset", "adjacent_day", "period_end", "second_date"}


def test_end_of_a_quarter_is_named_as_such() -> None:
    texts = [p.text for n in range(80) for p in implicit_phrases(date(1998, 3, 31), str(n))]

    assert "au dernier jour du premier trimestre 1998" in texts


@given(day=DAYS, seed=SEEDS)
def test_same_seed_same_phrases(day: date, seed: str) -> None:
    assert implicit_phrases(day, seed) == implicit_phrases(day, seed)


def test_the_second_date_is_later_and_known() -> None:
    day = date(2001, 5, 5)
    seconds = [
        p for n in range(80) for p in implicit_phrases(day, str(n)) if p.kind == "second_date"
    ]

    assert seconds
    for phrase in seconds:
        assert phrase.distractor is not None
        assert day < phrase.distractor <= date(2026, 8, 5)
        assert str(phrase.distractor.year) in phrase.text


@pytest.mark.parametrize("unit", ["mois", "jour", "an"])
def test_phrases_do_not_repeat_the_gold_amount(unit: str) -> None:
    wanted = parse_quantity("3" if unit != "jour" else "30", unit)
    assert wanted is not None
    for n in range(300):
        for phrase in implicit_phrases(date(2012, 3, 3), str(n), avoid=[wanted]):
            assert not any(same_quantity(wanted, q) for q in find_quantities(phrase.text))


def test_the_first_of_a_month_is_written_1er() -> None:
    phrase: DatePhrase = explicit_phrase(date(1994, 7, 1), "a")

    assert "1er juillet 1994" in phrase.text

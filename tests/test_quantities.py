from fractions import Fraction

import pytest

from millesime.quantities import (
    Quantity,
    Unit,
    find_quantities,
    normalise,
    parse_quantity,
    same_quantity,
)


def found(text: str) -> list[tuple[Fraction, Unit]]:
    return [(q.value, q.unit) for q in find_quantities(text)]


def quantity(value: str, unit: str) -> Quantity:
    parsed = parse_quantity(value, unit)
    assert parsed is not None
    return parsed


def test_normalise_replaces_special_spaces_and_apostrophes() -> None:
    assert normalise(" 1\u00a0500\u202f€  d\u2019une\u2009année\n\n") == "1 500 € d'une année"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Strings taken from the corpus.
        ("le pourcentage de 95 p. 100 est à nouveau atteint", [("95", Unit.PERCENT)]),
        ("le taux normal de l'impôt est fixé à 33 1/3 %. Toutefois", [("100/3", Unit.PERCENT)]),
        ("66 2/3 p. 100 de leur montant au titre de 1991", [("200/3", Unit.PERCENT)]),
        ("comprise entre 71.180 F et 86.120 F", [("71180", Unit.FRF), ("86120", Unit.FRF)]),
        ("d'une amende de 5.000 à 50.000 F.", [("50000", Unit.FRF)]),
        ("2° 1 802.67 € pour les autres produits", [("1802.67", Unit.EUR)]),
        ("sont fixés à 15,51 euros par mètre carré", [("15.51", Unit.EUR)]),
        ("10,73 F par tonne nette livrée", [("10.73", Unit.FRF)]),
        ("18 F par hectolitre", [("18", Unit.FRF)]),
        ("inférieur à 10 millions d'euros au cours", [("10000000", Unit.EUR)]),
        ("1,5 milliard d\u2019euros", [("1500000000", Unit.EUR)]),
        ("1 million de francs", [("1000000", Unit.FRF)]),
        ("2 millions et 3 millions de francs", [("3000000", Unit.FRF)]),
        ("Le taux est de 0,936 %", [("0.936", Unit.PERCENT)]),
        ("un pour cent à plusieurs pour cent sans excéder 15 %", [("1", "%"), ("15", "%")]),
        ("fixée à 1,20 p. cent.", [("1.2", Unit.PERCENT)]),
        ("vingt-cinq ans", [("25", Unit.YEAR)]),
        ("cent quatre-vingts jours", [("180", Unit.DAY)]),
        ("quatre vingt dix jours", [("90", Unit.DAY)]),
        ("vingt et un ans", [("21", Unit.YEAR)]),
        ("deux mois", [("2", Unit.MONTH)]),
        ("entre deux et cinq années", [("5", Unit.YEAR)]),
        ("deux cent cinquante euros", [("250", Unit.EUR)]),
        ("dans les 48 heures", [("48", Unit.HOUR)]),
        ("amende de 300.000 F", [("300000", Unit.FRF)]),
        ("1.500 euros et 1.5 %", [("1500", Unit.EUR), ("1.5", Unit.PERCENT)]),
        ("articles 12, 1 500 F", [("1500", Unit.FRF)]),
        ("l'article 200 est porté à 500 F", [("500", Unit.FRF)]),
    ],
)
def test_finds_amounts(text: str, expected: list[tuple[str, Unit]]) -> None:
    assert found(text) == [(Fraction(value), Unit(unit)) for value, unit in expected]


@pytest.mark.parametrize(
    "text",
    [
        "en zone B 1,11,95 euros en zone",
        "des articles 1,1,1,15,1,2 %",
        "à l'article 223 F , pour le calcul",
        "l'article 5 F",
        "Voir annexe IV, art. 164 F unvicies.",
        "Annexe III, art. 313 F",
        "(1) Annexe III, 73 F à 73 H.",
        "aux articles 164 F quinvicies et 164 F sexvicies",
        "à l'article 150-0 A, à l'article 150-0 F et au 1",
        "après l'article 39 F",
        "Les dispositions des articles 1599 C à 1599 F, 1599 I",
        "aux articles 1395 E et 1395 F ainsi qu'à",
        "au II du E de l'article 1594 F quinquies",
        "le 1594 F quinquies",
        "la zone B2 ans",
        "à compter de 1996",
        "5 pour mille du chiffre d'affaires",
        "douze mille francs",
        "1 million de tonnes",
        "5.1 Frais de voyage",
    ],
)
def test_skips_what_is_not_an_amount(text: str) -> None:
    assert find_quantities(text) == []


def test_offsets_refer_to_the_string_passed_in() -> None:
    text = "Seuil\u00a0: 1\u202f500\u00a0€ puis vingt-cinq ans"
    amounts = find_quantities(text)
    assert [q.raw for q in amounts] == ["1\u202f500\u00a0€", "vingt-cinq ans"]
    assert all(text[q.start : q.end] == q.raw for q in amounts)


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("33 1/3", "%", (Fraction(100, 3), Unit.PERCENT)),
        ("100.000", "F", (Fraction(100000), Unit.FRF)),
        ("1\u00a0500", "EUR", (Fraction(1500), Unit.EUR)),
        ("1,5 million", "euros", (Fraction(1500000), Unit.EUR)),
        ("deux", "mois", (Fraction(2), Unit.MONTH)),
        ("5 %", "%", (Fraction(5), Unit.PERCENT)),
        ("3", "h", (Fraction(3), Unit.HOUR)),
        ("10", "ans", (Fraction(10), Unit.YEAR)),
    ],
)
def test_parses_amounts_from_an_answer(
    value: str, unit: str, expected: tuple[Fraction, Unit]
) -> None:
    parsed = quantity(value, unit)
    assert (parsed.value, parsed.unit) == expected


@pytest.mark.parametrize(
    ("value", "unit"),
    [("", "%"), ("environ 5", "%"), ("5", ""), ("5", "kg"), ("5 €", "%"), ("5 à 6", "%")],
)
def test_rejects_what_is_not_one_amount(value: str, unit: str) -> None:
    assert parse_quantity(value, unit) is None


def test_written_forms_of_one_amount_are_the_same() -> None:
    assert same_quantity(quantity("100.000", "F"), quantity("100 000", "francs"))
    assert same_quantity(quantity("33,33", "%"), quantity("33 1/3", "%"))
    assert same_quantity(quantity("66 2/3", "%"), quantity("66,67", "%"))


def test_different_amounts_are_not_the_same() -> None:
    assert not same_quantity(quantity("5", "%"), quantity("5", "EUR"))
    assert not same_quantity(quantity("100", "F"), quantity("100", "EUR"))
    assert not same_quantity(quantity("33", "%"), quantity("33 1/3", "%"))
    assert not same_quantity(quantity("33,34", "%"), quantity("33 1/3", "%"))
    assert not same_quantity(quantity("12,5", "%"), quantity("12,45", "%"))

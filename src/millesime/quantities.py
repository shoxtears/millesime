"""French amounts with a unit, read the same way by gold extraction, scorer and verifier.

Precision matters more than recall: a number that may be a list fragment, an article number
or part of a larger figure is left out.
"""

import re
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction


class Unit(StrEnum):
    PERCENT = "%"
    EUR = "EUR"
    FRF = "F"
    YEAR = "an"
    MONTH = "mois"
    DAY = "jour"
    HOUR = "h"


@dataclass(frozen=True, slots=True)
class Quantity:
    value: Fraction
    unit: Unit
    start: int
    end: int
    raw: str


_UNIT_FORMS: dict[Unit, str] = {
    Unit.PERCENT: r"%|(?:p\.\s?100|p\.\s?cent|pour\s+cent)(?!\w)",
    Unit.EUR: r"€|euros?(?!\w)",
    # A lower-case "f" is never the franc.
    Unit.FRF: r"(?-i:F)(?!\w)|francs?(?!\w)",
    Unit.YEAR: r"(?:ans?|années?)(?!\w)",
    Unit.MONTH: r"mois(?!\w)",
    Unit.DAY: r"jours?(?!\w)",
    Unit.HOUR: r"heures?(?!\w)",
}
# Spellings an answer may use for a unit, beyond those looked for in running text.
_ANSWER_UNIT_FORMS: dict[Unit, str] = {
    Unit.PERCENT: rf"{_UNIT_FORMS[Unit.PERCENT]}|pour\s+100(?!\w)",
    Unit.EUR: rf"{_UNIT_FORMS[Unit.EUR]}|eur(?!\w)",
    Unit.FRF: rf"francs?\s+français(?!\w)|{_UNIT_FORMS[Unit.FRF]}|FRF(?!\w)",
    Unit.HOUR: rf"{_UNIT_FORMS[Unit.HOUR]}|h(?!\w)",
}

_WORD = (
    r"(?:une|un|deux|trois|quatorze|quatre|cinquante|cinq|six|sept|huit|neuf|dix|onze|douze"
    r"|treize|quinze|seize|vingts|vingt|trente|quarante|soixante|cents|cent|mille)(?!\w)"
)
_THOUSANDS_SEPARATOR = r"[ \u00a0\u2007\u2009\u202f.]"
_DIGITS = (
    # A number cannot start in the middle of a word, a fraction or another number.
    r"(?<![\w/])(?<!\d[.,-])"
    rf"(?P<integer>[1-9]\d{{0,2}}(?:{_THOUSANDS_SEPARATOR}\d{{3}})+(?!\d)|\d+)"
    r"(?:[.,](?P<decimals>\d+))?"
    r"(?P<third>\s+[12]/3|\s*[⅓⅔])?"
)
_MULTIPLIER = r"(?P<multiplier>millions?|milliards?)(?:\s+de(?=\s)|\s+d['\u2019])?"
_NUMBER = (
    rf"(?:{_DIGITS}|(?<![\w-])(?P<words>{_WORD}(?:(?:\s+|-)(?:et(?:\s+|-))?{_WORD})*))"
    rf"(?:\s+{_MULTIPLIER})?"
)
_AMOUNT = re.compile(rf"(?i:{_NUMBER}\s*(?P<unit>" + "|".join(_UNIT_FORMS.values()) + "))")
_ANSWER_NUMBER = re.compile(rf"(?i:{_NUMBER})")
# A unit as an answer states it. "par hectolitre", "/hl" or "par an" after it say what the
# amount applies to and leave the amount unchanged.
_ANSWER_UNIT = re.compile(
    rf"(?i:(?:{_MULTIPLIER}\s*)?(?P<unit>"
    + "|".join(_ANSWER_UNIT_FORMS.get(unit, form) for unit, form in _UNIT_FORMS.items())
    + r")(?P<tail>\s*/.*|\s+par\s.*)?)"
)
# A rate glued to the year before it, as in "en 2010,20 % en 2011".
_YEAR_BEFORE_RATE = re.compile(r"(?:19|20)\d\d")

_LATIN_SUFFIX = (
    r"(?:bis|ter|quater|quinquies|sexies|septies|octies|nonies|[a-z]*(?:decies|vicies))\b"
)
_ARTICLE_ITEM = (
    r"(?:[LRDA]\.?\s*)?\*?\d+(?:[.-]\d+)*"
    rf"(?:\s+(?:{_LATIN_SUFFIX}|[A-Z]{{1,3}}\b)|-\d+)*"
)
_AFTER_ARTICLE = re.compile(
    r"\b(?i:articles?\s+|art\.\s*|annexe\s+[IV]+,\s*)"
    rf"(?:{_ARTICLE_ITEM}\s*(?:,|et\b|ou\b|à\b)\s*)*"
    r"(?:[LRDA]\.?\s*)?\*?\Z"
)
_FOLLOWED_BY_SUFFIX = re.compile(rf"\s+{_LATIN_SUFFIX}")
_INSIDE_LARGER_FIGURE = re.compile(r"(?i:\b(?:millions?|milliards?|mille))\s+\Z")


def _spellings() -> dict[tuple[str, ...], int]:
    """Every way to write 1 to 999, so that "deux trois" is not read as a number."""
    units = ["un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf"]
    teens = ["dix", "onze", "douze", "treize", "quatorze", "quinze", "seize"]
    tens_words = ["vingt", "trente", "quarante", "cinquante", "soixante"]
    below_twenty: list[tuple[str, ...]] = [(word,) for word in units + teens] + [
        ("dix", word) for word in units[6:]
    ]
    below_hundred: dict[tuple[str, ...], int] = {
        words: value for value, words in enumerate(below_twenty, start=1)
    }
    for tens, word in enumerate(tens_words, start=2):
        below_hundred[(word,)] = 10 * tens
        below_hundred[(word, "et", "un")] = 10 * tens + 1
        for value, unit in enumerate(units[1:], start=2):
            below_hundred[(word, unit)] = 10 * tens + value
    below_hundred[("soixante", "et", "onze")] = 71
    for value, words in enumerate(below_twenty, start=1):
        if value >= 10:
            below_hundred[("soixante", *words)] = 60 + value
        below_hundred[("quatre", "vingt", *words)] = 80 + value
    below_hundred[("quatre", "vingt")] = 80

    spellings = dict(below_hundred)
    for hundreds in range(1, 10):
        head = ("cent",) if hundreds == 1 else (units[hundreds - 1], "cent")
        spellings[head] = 100 * hundreds
        for words, value in below_hundred.items():
            spellings[(*head, *words)] = 100 * hundreds + value
    return spellings


_SPELLINGS = _spellings()
_SINGULAR = {"une": "un", "vingts": "vingt", "cents": "cent"}


def normalise(text: str) -> str:
    """One space between words and a plain apostrophe, so that quotes compare verbatim."""
    return " ".join(text.split()).replace("\u2019", "'").replace("\u2018", "'")


def find_quantities(text: str) -> list[Quantity]:
    """Amounts in order of appearance; offsets refer to `text` as passed."""
    quantities: list[Quantity] = []
    for match in _AMOUNT.finditer(text):
        read = _read_words(match) if match["words"] else _read_digits(match)
        if read is None:
            continue
        value, start = read
        unit = _unit_of(match["unit"])
        if unit is Unit.PERCENT and (rate := _rate_after_year(match)) is not None:
            value, start = rate
        before = text[max(0, start - 200) : start]
        if _INSIDE_LARGER_FIGURE.search(before) or _is_not_an_amount(text, match, unit, before):
            continue
        value *= _factor(match["multiplier"])
        quantities.append(Quantity(value, unit, start, match.end(), text[start : match.end()]))
    return quantities


def parse_quantity(value: str, unit: str) -> Quantity | None:
    """The single amount an answer states as `value` and `unit`, or None.

    `value` may repeat its unit. Offsets refer to the normalised value and stop at the end of
    the amount, before anything like "par an".
    """
    wanted = _read_unit(normalise(unit))
    if wanted is None:
        return None
    wanted_unit, wanted_factor = wanted
    written = normalise(value)
    match = _ANSWER_NUMBER.match(written)
    if match is None:
        return None
    read = _read_words(match) if match["words"] else _read_digits(match)
    if read is None or read[1] != 0:
        return None
    number, factor, end = read[0], _factor(match["multiplier"]), match.end()
    if rest := written[end:].lstrip():
        carried = _ANSWER_UNIT.fullmatch(rest)
        if carried is None or (stated := _read_unit(rest)) is None or stated[0] is not wanted_unit:
            return None
        if factor != 1 and stated[1] != 1:
            return None
        factor *= stated[1]
        end = len(written) - len(rest) + carried.end("unit")
    if factor != 1 and wanted_factor != 1 and factor != wanted_factor:
        return None
    # "10 millions" with the unit "millions d'euros" states the multiplier twice, not squared.
    scale = factor if factor != 1 else wanted_factor
    return Quantity(number * scale, wanted_unit, 0, end, written[:end])


def same_quantity(a: Quantity, b: Quantity) -> bool:
    if a.unit is not b.unit:
        return False
    return a.value == b.value or _rounds(a.value, b.value) or _rounds(b.value, a.value)


def _rounds(decimal: Fraction, third: Fraction) -> bool:
    """True when `decimal` is a rounding of `third`, a value ending in 1/3 or 2/3."""
    if third.denominator != 3:
        return False
    places = next((n for n in range(1, 10) if (decimal * 10**n).denominator == 1), None)
    return places is not None and abs(decimal - third) <= Fraction(1, 2 * 10**places)


def _named_unit(text: str) -> Unit | None:
    if text in Unit:
        return Unit(text)
    for unit, form in _UNIT_FORMS.items():
        if re.fullmatch(_ANSWER_UNIT_FORMS.get(unit, form), text, re.IGNORECASE):
            return unit
    return None


def _read_unit(text: str) -> tuple[Unit, int] | None:
    """The unit `text` names and the multiplier in front of it, or None."""
    match = _ANSWER_UNIT.fullmatch(text)
    # A tail with an amount of its own would make this two amounts.
    if match is None or find_quantities(match["tail"] or ""):
        return None
    unit = _named_unit(match["unit"])
    return None if unit is None else (unit, _factor(match["multiplier"]))


def _factor(multiplier: str | None) -> int:
    if multiplier is None:
        return 1
    return 10**9 if multiplier.lower().startswith("milliard") else 10**6


def _unit_of(written: str) -> Unit:
    unit = _named_unit(written)
    assert unit is not None, f"matched an unknown unit: {written!r}"
    return unit


def _read_digits(match: re.Match[str]) -> tuple[Fraction, int]:
    value = Fraction(re.sub(r"\D", "", match["integer"]))
    if decimals := match["decimals"]:
        value += Fraction(int(decimals), 10 ** len(decimals))
    if third := match["third"]:
        value += Fraction(2 if third.strip() in ("⅔", "2/3") else 1, 3)
    return value, match.start("integer")


def _rate_after_year(match: re.Match[str]) -> tuple[Fraction, int] | None:
    """The rate and its offset when what reads as a decimal number is "year,rate"."""
    integer, decimals = match["integer"], match["decimals"]
    if integer is None or decimals is None or not _YEAR_BEFORE_RATE.fullmatch(integer):
        return None
    if match.string[match.end("integer")] != ",":
        return None
    whole, _ = _read_digits(match)
    third = whole - int(integer) - Fraction(int(decimals), 10 ** len(decimals))
    return Fraction(int(decimals)) + third, match.start("decimals")


def _read_words(match: re.Match[str]) -> tuple[Fraction, int] | None:
    """The longest valid number ending the run: "deux et cinq ans" holds 5 years."""
    tokens = list(re.finditer(r"[^\s-]+", match["words"].lower()))
    words = [_SINGULAR.get(token[0], token[0]) for token in tokens]
    if "mille" in words:
        return None
    for first, token in enumerate(tokens):
        if (value := _SPELLINGS.get(tuple(words[first:]))) is not None:
            return Fraction(value), match.start("words") + token.start()
    return None


def _is_not_an_amount(text: str, match: re.Match[str], unit: Unit, before: str) -> bool:
    integer = match["integer"]
    if integer is None:
        return False
    if unit is Unit.YEAR:
        return re.fullmatch(r"(?:1[89]|20)\d\d", integer) is not None
    # "223 F" and "1594 F quinquies" are article numbers.
    if match["unit"] != "F" or not integer.isdigit() or match["decimals"]:
        return False
    return bool(_AFTER_ARTICLE.search(before) or _FOLLOWED_BY_SUFFIX.match(text, match.end()))

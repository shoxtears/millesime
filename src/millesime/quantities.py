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
# Units whose value is not how text writes them.
_SYMBOLS: dict[Unit, str] = {Unit.EUR: "€", Unit.HOUR: "heure"}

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
_AMOUNT = re.compile(
    rf"(?i:(?:{_DIGITS}|(?<![\w-])(?P<words>{_WORD}(?:(?:\s+|-)(?:et(?:\s+|-))?{_WORD})*))"
    r"(?:\s+(?P<multiplier>millions?|milliards?)(?:\s+de(?=\s)|\s+d['\u2019])?)?"
    r"\s*(?P<unit>" + "|".join(_UNIT_FORMS.values()) + "))"
)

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
        before = text[max(0, start - 200) : start]
        if _INSIDE_LARGER_FIGURE.search(before) or _is_not_an_amount(text, match, unit, before):
            continue
        if multiplier := match["multiplier"]:
            value *= 10**9 if multiplier.lower().startswith("milliard") else 10**6
        quantities.append(Quantity(value, unit, start, match.end(), text[start : match.end()]))
    return quantities


def parse_quantity(value: str, unit: str) -> Quantity | None:
    """The single amount an answer states as `value` and `unit`, or None."""
    wanted = _named_unit(unit.strip())
    if wanted is None:
        return None
    written = normalise(value)
    # The value sometimes repeats its unit ("5 %"), so it is tried on its own first.
    for candidate in (written, f"{written} {_SYMBOLS.get(wanted, wanted.value)}"):
        found = find_quantities(candidate)
        if len(found) == 1 and found[0].unit is wanted and found[0].raw == candidate:
            return found[0]
    return None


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
        if re.fullmatch(form, text, re.IGNORECASE):
            return unit
    return None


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

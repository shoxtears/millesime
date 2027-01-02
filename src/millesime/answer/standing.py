"""Whether an amount stands in the version of an article in force on a date, without any model.

The two mistakes do not weigh the same: "not stated" calls an amount wrong, so whatever leaves a
doubt counts as unreadable: a bare number, a part in words, the same in another unit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from fractions import Fraction

from millesime.answer.verifier import Versions, backed, bare_numbers
from millesime.article_text import article_lines
from millesime.quantities import Quantity, Unit, find_quantities, normalise, parse_quantity
from millesime.store.query import ArticleVersion

# "(5)" after a word or a line is the mark of a footnote.
_MARKS = re.compile(r"\(\d{1,2}\)")
# "deux mille francs": no reader here turns it into a number. "pour mille" is a unit.
_SPELLED_THOUSANDS = re.compile(r"(?<!pour )\bmille\b", re.IGNORECASE)
_PER_THOUSAND = re.compile(r"\bpour mille\b|\bp\. ?1 ?000\b|‰", re.IGNORECASE)
# A table may give its figures in thousands or millions, as its header says.
_SCALES = (("millier", 10**3), ("million", 10**6), ("milliard", 10**9))
# "la moitié de leur valeur", "trois quarts", "19/33".
_PARTS = {
    "moitié": 2,
    "demi": 2,
    "tiers": 3,
    "quart": 4,
    "cinquième": 5,
    "sixième": 6,
    "septième": 7,
    "huitième": 8,
    "neuvième": 9,
    "dixième": 10,
    "douzième": 12,
    "quinzième": 15,
    "vingtième": 20,
    "centième": 100,
}
_PART = re.compile(rf"\b({'|'.join(_PARTS)})s?\b", re.IGNORECASE)
_RATIO = re.compile(r"(?<![\d/])(\d{1,3}) ?/ ?(\d{1,3})(?![\d/])")
# What one unit is worth in days, or in euros: "36 mois" for 3 years.
_DAYS = {Unit.YEAR: Fraction(365), Unit.MONTH: Fraction(365, 12), Unit.DAY: Fraction(1)}
_EUROS = {Unit.EUR: Fraction(1), Unit.FRF: Fraction(100_000, 655_957)}


class Stand(StrEnum):
    STATED = "stated"
    NOT_STATED = "not_stated"
    NO_VERSION = "no_version"
    UNREADABLE = "unreadable"


@dataclass(frozen=True, slots=True)
class Standing:
    """`version` is the one looked at: None when the article has none that day."""

    result: Stand
    version: ArticleVersion | None


def standing(store: Versions, cid: str, on: date, value: str, unit: str) -> Standing:
    version = store.in_force(cid, on)
    if version is None:
        return Standing(Stand.NO_VERSION, None)
    amount = parse_quantity(value, unit)
    if amount is None:
        return Standing(Stand.UNREADABLE, version)
    return Standing(_look(amount, version), version)


def _look(amount: Quantity, version: ArticleVersion) -> Stand:
    texts = [normalise(version.text), normalise(version.nota)]
    quantities = [q for text in texts for q in find_quantities(text)]
    if backed(amount, quantities, set()):
        return Stand.STATED
    in_doubt = (
        _bare(amount, version, texts)
        or _converted(amount, quantities)
        or any(_spelled(amount, text) for text in texts)
    )
    return Stand.UNREADABLE if in_doubt else Stand.NOT_STATED


def _bare(amount: Quantity, version: ArticleVersion, texts: list[str]) -> bool:
    """The number stands without a unit: the cell of a table, or the number of a paragraph."""
    # Line by line too: the cells "50" and "100" of a table read as 50 100 once joined.
    lines = [version.text[a:b] for a, b in article_lines(version.body_html, version.body_text)]
    pieces = [*texts, *map(normalise, lines), *map(normalise, version.nota.splitlines())]
    numbers = set[Fraction]().union(*(bare_numbers(_MARKS.sub(" ", piece)) for piece in pieces))
    words = " ".join(texts).lower()
    scales = [1, *(scale for word, scale in _SCALES if word in words)]
    return any(amount.value / scale in numbers for scale in scales)


def _converted(amount: Quantity, quantities: list[Quantity]) -> bool:
    """The text gives about the same in another unit."""
    for worth in (_DAYS, _EUROS):
        if amount.unit not in worth:
            continue
        wanted = amount.value * worth[amount.unit]
        for other in quantities:
            if other.unit is amount.unit or other.unit not in worth:
                continue
            if abs(other.value * worth[other.unit] - wanted) <= wanted / 25:
                return True
    return False


def _spelled(amount: Quantity, text: str) -> bool:
    """The text may say the amount in words, or as a part of something."""
    if amount.unit is not Unit.PERCENT:
        return amount.value >= 1000 and _SPELLED_THOUSANDS.search(text) is not None
    # Nobody writes 10 % or more as so many per thousand.
    if amount.value < 10 and _PER_THOUSAND.search(text):
        return True
    share = amount.value / 100
    wholes = [_PARTS[part.lower()] for part in _PART.findall(text)]
    # Two thirds count as 66 % and as 66,67 %.
    if any(abs(share * n - round(share * n)) <= Fraction(n, 100) and share * n > 0 for n in wholes):
        return True
    ratios = [(int(a), int(b)) for a, b in _RATIO.findall(text) if int(b)]
    return any(abs(Fraction(a, b) - share) <= Fraction(1, 100) for a, b in ratios)

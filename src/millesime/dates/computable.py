"""Whether a date the model gives follows from the words it says it read.

The model may choose which words matter; it may not supply a day of its own.
"""

import re
from datetime import date, timedelta

from millesime.dates.calendar import Precision, add_months, period_end
from millesime.dates.expressions import (
    DURATION_UNIT,
    NUMBER,
    count,
    find_expressions,
    fold,
    stray_years,
)

_Period = tuple[date, Precision]

_FROM_TODAY = re.compile(
    r"\b(?:derni(?:er|ère)|prochaine?|passée?|hier|demain|aujourd'hui|actuel\w*|ce\s+jour|il\s+y\s+a"
    r"|dans)\b",
    re.IGNORECASE,
)
_POINTS_ELSEWHERE = re.compile(
    r"\b(?:après|avant|suivante?|précédente?|même|cette|ce|alors|veille|lendemain|plus\s+t\w+"
    r"|décès|mort|acte|cession|vente|donation|bail|clôture|exercice)\b",
    re.IGNORECASE,
)
_DURATION = re.compile(rf"({NUMBER})\s+({DURATION_UNIT})", re.IGNORECASE)
_BACKWARDS = re.compile(r"\b(?:avant|plus\s+tôt|il\s+y\s+a)\b", re.IGNORECASE)
_NEXT = re.compile(r"\b(an|année|mois)\s+(suivante?|prochaine?)\b", re.IGNORECASE)
_PREVIOUS = re.compile(
    r"\b(an|année|mois)\s+(précédente?|derni(?:er|ère)|passée?)\b", re.IGNORECASE
)
_NAMED_DAYS = {r"no[eë]l": (12, 25), r"saint-sylvestre": (12, 31), r"jour\s+de\s+l'an": (1, 1)}


def computable(day: date, words: str, question: str, today: date) -> bool:
    words = fold(words)
    bases: list[_Period] = _periods(words)
    if not bases:
        if _FROM_TODAY.search(words):
            bases = [(today, "day")]
        elif _POINTS_ELSEWHERE.search(words):
            bases = _periods(fold(question))
    return any(day in _reachable(base, words) for base in bases)


def _periods(text: str) -> list[_Period]:
    expressions = find_expressions(text)
    written: list[_Period] = [(e.value, e.precision) for e in expressions if e.value]
    bare: list[_Period] = [
        (date(int(m["y"]), 1, 1), "year") for m in stray_years(text, expressions)
    ]
    return written + bare


def _reachable(base: _Period, words: str) -> set[date]:
    start, precision = base
    days = {start, period_end(start, precision)}
    for name, (month, number) in _NAMED_DAYS.items():
        if re.search(name, words, re.IGNORECASE):
            days.add(date(start.year, month, number))

    for pattern, sign in ((_NEXT, 1), (_PREVIOUS, -1)):
        for match in pattern.finditer(words):
            if match[1].lower() == "mois":
                moved = add_months(start.replace(day=1), sign)
                days |= {moved, period_end(moved, "month")}
            else:
                moved = date(start.year + sign, 1, 1)
                days |= {moved, period_end(moved, "year")}

    shifted = _shifted(start, words)
    if shifted != start:
        days.add(shifted)
    lower = words.lower()
    if "veille" in lower or "avant" in lower:
        days |= {day - timedelta(days=1) for day in days}
    if "lendemain" in lower:
        days |= {day + timedelta(days=1) for day in days}
    return days


def _shifted(start: date, words: str) -> date:
    """`start` moved by every duration the words state, "moins" turning one backwards."""
    sign = -1 if _BACKWARDS.search(words) else 1
    moved = start
    for match in _DURATION.finditer(words):
        number = count(match[1])
        if number is None:
            continue
        less = words[: match.start()].rstrip().lower().endswith("moins")
        number *= -1 if less else sign
        unit = match[2].lower()
        if unit.startswith("jour"):
            moved += timedelta(days=number)
        elif unit.startswith("semaine"):
            moved += timedelta(weeks=number)
        else:
            moved = add_months(moved, number if unit == "mois" else 12 * number)
    return moved

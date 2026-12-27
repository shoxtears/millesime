"""Work out the day behind the words the model picked.

The model says which words of the question give the day of the operation; every date and every
piece of arithmetic comes from the program, so the model cannot supply a day of its own.
"""

import re
from dataclasses import dataclass
from datetime import date, timedelta

from millesime.dates.calendar import Precision, add_months, period_end
from millesime.dates.expressions import (
    DURATION_UNIT,
    NUMBER,
    TODAY,
    Expression,
    count,
    find_expressions,
    fold,
    stray_years,
)


def _words(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.IGNORECASE)


# Counted from today.
_FROM_TODAY = _words(
    rf"il\s+y\s+a\s+{NUMBER}\s+{DURATION_UNIT}|avant-hier|après-demain|hier|demain"
    # "dans les deux ans" is a time limit; "dans deux ans" is a day counted from today.
    rf"|dans\s+{NUMBER}\s+{DURATION_UNIT}(?!\s+(?:suivant|après|à\s+compter|de|du)\b)"
    r"|(?:an|année|mois)\s+(?:derni(?:er|ère)|passée?|prochaine?)"
)
# Counted from another date of the question.
_FROM_ANOTHER = _words(
    r"suivante?s?|précédente?s?|veille|surlendemain|lendemain|cette\s+date|ce\s+jour-là"
    r"|même\s+(?:date|jour|année)|alors"
)
_PERIOD_AWAY = _words(
    r"(?P<unit>an|année|mois)\s+(?P<way>derni(?:er|ère)|passée?|précédente?|prochaine?|suivante?)"
)
_OFFSET_CUE = _words(
    r"après|plus\s+tard|plus\s+tôt|avant|à\s+compter|à\s+partir|suivant|majorée?|augmentée?|moins"
    r"|(?<!de\s)plus(?=\s+(?:\d|un))|il\s+y\s+a|terme|expiration|issue|au\s+bout"
    rf"|dans(?=\s+{NUMBER}\s+{DURATION_UNIT})"
)
_BACKWARDS = _words(r"avant|plus\s+tôt|il\s+y\s+a")
_DURATION = re.compile(rf"({NUMBER})\s+({DURATION_UNIT})(\s+et\s+demie?(?!\w))?", re.IGNORECASE)
# What follows says the same duration again: "un an et demi, soit dix-huit mois".
_RESTATED = _words(r"soit|c'est-à-dire")
_END = _words(r"fin|dernier\s+jour|terme|clôture|exercice\s+clos")
_UNKNOWABLE = _words(
    r"milieu|mi-\w+|entrée\s+en\s+vigueur|(?:premier\s+jour|début)\s+(?:de\s+l'|d'un\s+)?exercice\s+clos"
)
_LAST_MONTH_OF = _words(r"dernier\s+mois")
_DAY_SHIFTS = (("surlendemain", 2), ("lendemain", 1), ("veille", -1))
_NAMED_DAYS = re.compile(
    r"(?P<name>no[eë]l|saint-sylvestre|jour\s+de\s+l'an)\s+(?:de\s+(?:l'année\s+)?)?"
    r"(?P<year>(?:19|20)\d\d)",
    re.IGNORECASE,
)
_NAMED = {"no": (12, 25), "sa": (12, 31), "jo": (1, 1)}
# Also "les revenus de 2011 puis ceux de 2013".
_INCOME_LEAD = re.compile(
    r"\brevenus\s+(?:(?:[\w']+\s+){0,3}?|[^.;?!]*\b(?:ceux|celui)\s+(?:de\s+)?)\Z", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class Mention:
    """Words of the question; `counted_from` is the position of the mention they count from."""

    words: str
    counted_from: int


@dataclass(frozen=True, slots=True)
class _Found:
    value: date
    precision: Precision
    start: int


def quoted(words: str, question: str) -> re.Match[str] | None:
    """Where the question holds these words, spacing and apostrophes aside."""
    tokens = words.split()
    if not tokens:
        return None
    pattern = r"\s+".join(re.sub("['\u2019]", "['\u2019]", re.escape(t)) for t in tokens)
    return re.search(pattern, question, re.IGNORECASE)


def derive(index: int, mentions: list[Mention], question: str, today: date) -> date | None:
    """The day `mentions[index]` stands for, or None when the words do not settle it."""
    return _derive(index, mentions, question, today, frozenset())


def _derive(
    index: int, mentions: list[Mention], question: str, today: date, seen: frozenset[int]
) -> date | None:
    if index in seen:
        return None
    match = quoted(mentions[index].words, question)
    if match is None:
        return None
    folded = fold(question)
    words = folded[match.start() : match.end()]
    if _UNKNOWABLE.search(words):
        return None

    written = _written(folded, match.start(), match.end())
    if len({w.value for w in written}) > 1:
        return None
    if written:
        base, precision = written[0].value, written[0].precision
        day = _within(words, folded, written[0])
    else:
        precision = "day"
        if _FROM_TODAY.search(words) or TODAY.search(words):
            base = today
        else:
            earlier = _referred(index, mentions, question, today, seen, words, match.start())
            # "l'année précédente" in a question with no date at all can only mean today's.
            if (
                earlier is None
                and _PERIOD_AWAY.search(words)
                and not _written(folded, 0, len(folded))
            ):
                earlier = today
            if earlier is None:
                return None
            base = earlier
        day = base

    if away := _PERIOD_AWAY.search(words):
        way = away["way"].lower()
        step = -1 if way.startswith(("derni", "pass", "précéd")) else 1
        if away["unit"].lower() == "mois":
            return add_months(base.replace(day=1), step)
        year = date(base.year + step, 1, 1)
        income = _INCOME_LEAD.search(folded, 0, match.start() + away.start())
        return period_end(year, "year") if income or "revenus" in words.lower() else year
    if precision == "day":
        day = _moved(day, words)
    return day


def _referred(
    index: int,
    mentions: list[Mention],
    question: str,
    today: date,
    seen: frozenset[int],
    words: str,
    start: int,
) -> date | None:
    """The date these undated words count from, if they do count from one."""
    counts = _DURATION.search(words) and _OFFSET_CUE.search(words)
    if not (counts or _FROM_ANOTHER.search(words)):
        return None
    source = mentions[index].counted_from
    if 0 <= source < len(mentions) and source != index:
        return _derive(source, mentions, question, today, seen | {index})
    folded = fold(question)
    before = _written(folded, 0, start)
    return before[-1].value if before else None


def _written(folded: str, start: int, end: int) -> list[_Found]:
    """The dates spelled out inside `folded[start:end]`, read in the light of the whole question."""
    named: list[_Found] = []
    for m in _NAMED_DAYS.finditer(folded, start, end):
        month, number = _NAMED[m["name"][:2].lower()]
        named.append(_Found(date(int(m["year"]), month, number), "day", m.start()))
    if named:
        return named
    expressions: list[Expression] = find_expressions(folded)
    found = [
        _Found(e.value, e.precision, e.start)
        for e in expressions
        if e.value and e.start < end and start < e.end
    ]
    found += [
        _Found(date(int(m["y"]), 1, 1), "year", m.start())
        for m in stray_years(folded, expressions)
        if start <= m.start() < end
    ]
    return sorted(found, key=lambda f: f.start)


def _within(words: str, folded: str, found: _Found) -> date:
    """The day of a written period that the words mean: its start unless they say its end."""
    if found.precision == "year" and (
        "revenus" in words.lower() or _INCOME_LEAD.search(folded, 0, found.start)
    ):
        return period_end(found.value, "year")
    if found.precision == "day":
        return found.value
    last = period_end(found.value, found.precision)
    if _LAST_MONTH_OF.search(words):
        return last.replace(day=1)
    return last if _END.search(words) else found.value


def _moved(day: date, words: str) -> date:
    """`day` shifted by what the words add to it or take from it."""
    for name, days in _DAY_SHIFTS:
        if re.search(rf"(?<!\w){name}(?!\w)", words, re.IGNORECASE):
            day += timedelta(days=days)
            break
    if not _OFFSET_CUE.search(words):
        return day
    direction = -1 if _BACKWARDS.search(words) else 1
    restated = _RESTATED.search(words)
    if restated and _DURATION.search(words, 0, restated.start()):
        words = words[: restated.start()]
    for match in _DURATION.finditer(words):
        number = count(match[1])
        if number is None:
            continue
        less = words[: match.start()].rstrip().lower().endswith("moins")
        number *= -1 if less else direction
        unit = match[2].lower()
        half = (-1 if number < 0 else 1) if match[3] else 0
        if unit.startswith("jour"):
            day += timedelta(days=number)
        elif unit.startswith("semaine"):
            day += timedelta(weeks=number)
        elif unit == "mois":
            day = add_months(day, number) + timedelta(days=15 * half)
        else:
            day = add_months(day, 12 * number + 6 * half)
    return day

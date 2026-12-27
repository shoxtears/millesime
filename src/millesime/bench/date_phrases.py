"""Write a date the way a question might give it, directly or through a small calculation.

Each phrase is built backwards from the gold date, so it evaluates to that date by
construction and needs nothing from outside the question. This module shares no code with the
resolver that reads dates, so that one cannot hide the mistakes of the other.
"""

import calendar
import hashlib
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel

from millesime.bench.eligibility import FREEZE
from millesime.quantities import Quantity, find_quantities, same_quantity

PhraseKind = Literal["explicit", "event", "offset", "adjacent_day", "period_end", "second_date"]


# Inside the class below, `date` names the field.
_Day = date


class DatePhrase(BaseModel, frozen=True):
    """`distractor` is a second date the phrase mentions, of which only the year is written."""

    text: str
    date: date
    kind: PhraseKind
    distractor: _Day | None = None


_MONTHS = [
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
]  # fmt: skip
_EXPLICIT_FORMS = ("le {}", "au {}", "à la date du {}")
# Noun with "de" for "à la date ...", bare noun for offsets, participle agreeing with it,
# and the form that takes a second, irrelevant date.
_EVENTS = (
    ("de la signature de l'acte", "la signature de l'acte", "intervenue",
     "pour un acte signé le {} et contrôlé en {}"),
    ("du dépôt de la déclaration", "le dépôt de la déclaration", "intervenu",
     "pour une déclaration déposée le {} et vérifiée en {}"),
    ("du décès", "le décès", "survenu",
     "pour un décès survenu le {} et déclaré à l'administration en {}"),
    ("de la cession", "la cession", "intervenue",
     "pour une cession conclue le {} et contrôlée en {}"),
    ("de la livraison", "la livraison", "effectuée",
     "pour une livraison effectuée le {} et contrôlée en {}"),
    ("du contrôle", "le contrôle", "engagé",
     "pour un contrôle engagé le {} et clos en {}"),
    ("du paiement", "le paiement", "effectué",
     "pour un paiement effectué le {} et contrôlé en {}"),
    ("de la clôture de l'exercice", "la clôture de l'exercice", "intervenue",
     "pour un exercice clos le {} et vérifié en {}"),
)  # fmt: skip
_COUNT_WORDS = [
    "zéro", "un", "deux", "trois", "quatre", "cinq",
    "six", "sept", "huit", "neuf", "dix", "onze",
]  # fmt: skip
_DAY_COUNTS = (10, 15, 20, 30, 45, 60, 90)
_MONTH_COUNTS = (2, 3, 4, 6, 8, 9, 11, 18)
_YEAR_COUNTS = (2, 3, 4, 5)
# Later than this in a month, adding months can fall on a day the target month lacks.
_SAFE_DAY = 28
# Leaves room for a second date that is clearly after the first.
# Draws after which the search for further kinds gives up.
_ATTEMPTS = 100
_SECOND_DATE_GAP = 30


def pick(seed: str, label: str, count: int) -> int:
    """A number below `count` that depends only on the seed and the label."""
    return int(hashlib.sha256(f"{seed}:{label}".encode()).hexdigest(), 16) % count


def format_day(day: date) -> str:
    number = "1er" if day.day == 1 else str(day.day)
    return f"{number} {_MONTHS[day.month - 1]} {day.year}"


def explicit_phrase(day: date, seed: str) -> DatePhrase:
    form = _EXPLICIT_FORMS[pick(seed, "explicit", len(_EXPLICIT_FORMS))]
    return DatePhrase(text=form.format(format_day(day)), date=day, kind="explicit")


def implicit_phrases(
    day: date, seed: str, *, avoid: Sequence[Quantity] = ()
) -> tuple[DatePhrase, ...]:
    """Phrases of one kind, one per event that could carry it, so that wording can choose.

    `avoid` holds the gold amounts: "trois mois après" must not give away a period of three
    months.
    """
    return implicit_phrase_sets(day, seed, avoid=avoid, kinds=1)[0]


def implicit_phrase_sets(
    day: date, seed: str, *, avoid: Sequence[Quantity] = (), kinds: int = 3
) -> list[tuple[DatePhrase, ...]]:
    """The phrases of up to `kinds` different kinds, in the order the seed draws them."""
    builders: list[Callable[[date, str], tuple[DatePhrase, ...]]] = [
        _event,
        _offset,
        _adjacent_day,
        _period_end,
    ]
    if day + timedelta(days=_SECOND_DATE_GAP) < FREEZE:
        builders.append(_second_date)
    sets: list[tuple[DatePhrase, ...]] = []
    used: set[int] = set()
    attempt = 0
    # A kind that always states an avoided amount must not keep the search going for ever.
    while len(sets) < kinds and len(used) < len(builders) and (attempt < _ATTEMPTS or not sets):
        drawn = f"{seed}:{attempt}"
        attempt += 1
        chosen = pick(drawn, "kind", len(builders))
        if chosen in used:
            continue
        phrases = builders[chosen](day, drawn)
        if not any(_states(p.text, avoid) for p in phrases):
            sets.append(phrases)
            used.add(chosen)
    return sets


def _states(text: str, amounts: Sequence[Quantity]) -> bool:
    return any(same_quantity(found, a) for found in find_quantities(text) for a in amounts)


def _event(day: date, seed: str) -> tuple[DatePhrase, ...]:
    return tuple(
        DatePhrase(
            text=f"à la date {of_noun}, {participle} le {format_day(day)}", date=day, kind="event"
        )
        for of_noun, _, participle, _ in _EVENTS
    )


def _offset(day: date, seed: str) -> tuple[DatePhrase, ...]:
    """Days work for any date; months and years only where both directions agree."""
    units = ["jours", "mois", "ans"] if day.day <= _SAFE_DAY else ["jours"]
    unit = units[pick(seed, "unit", len(units))]
    counts = {"jours": _DAY_COUNTS, "mois": _MONTH_COUNTS, "ans": _YEAR_COUNTS}[unit]
    count = counts[pick(seed, "count", len(counts))]
    after = bool(pick(seed, "direction", 2))
    base = _event_day(day, count, unit, after=after)
    # The event is said to have happened, so it cannot lie after "today".
    if base > FREEZE:
        after, base = True, _event_day(day, count, unit, after=True)
    amount = _COUNT_WORDS[count] if count < len(_COUNT_WORDS) else str(count)
    direction = "après" if after else "avant"
    return tuple(
        DatePhrase(
            text=f"{amount} {unit} {direction} {noun}, {participle} le {format_day(base)}",
            date=day,
            kind="offset",
        )
        for _, noun, participle, _ in _EVENTS
    )


def _event_day(day: date, count: int, unit: str, *, after: bool) -> date:
    """The day of the event, given that `day` is `count` units after or before it."""
    back = -count if after else count
    if unit == "jours":
        return day + timedelta(days=back)
    return _add_months(day, back * (12 if unit == "ans" else 1))


def _add_months(day: date, months: int) -> date:
    year, month = divmod(day.year * 12 + day.month - 1 + months, 12)
    return date(year, month + 1, day.day)


def _adjacent_day(day: date, seed: str) -> tuple[DatePhrase, ...]:
    if pick(seed, "side", 2):
        text = f"la veille du {format_day(day + timedelta(days=1))}"
    else:
        text = f"le lendemain du {format_day(day - timedelta(days=1))}"
    return (DatePhrase(text=text, date=day, kind="adjacent_day"),)


def _period_end(day: date, seed: str) -> tuple[DatePhrase, ...]:
    """A quarter or month is named when the date ends one; any date can close an exercise."""
    last = calendar.monthrange(day.year, day.month)[1]
    if day.day == last and day.month % 3 == 0:
        ordinal = ("premier", "deuxième", "troisième", "quatrième")[day.month // 3 - 1]
        text = f"au dernier jour du {ordinal} trimestre {day.year}"
    elif day.day == last:
        month = _MONTHS[day.month - 1]
        of = "d'" if month[0] in "ao" else "de "
        text = f"au dernier jour du mois {of}{month} {day.year}"
    else:
        text = f"à la clôture de l'exercice, le {format_day(day)}"
    return (DatePhrase(text=text, date=day, kind="period_end"),)


def _second_date(day: date, seed: str) -> tuple[DatePhrase, ...]:
    first = day + timedelta(days=_SECOND_DATE_GAP)
    other = first + timedelta(days=pick(seed, "second", (FREEZE - first).days + 1))
    return tuple(
        DatePhrase(
            text=form.format(format_day(day), other.year),
            date=day,
            kind="second_date",
            distractor=other,
        )
        for *_, form in _EVENTS
    )

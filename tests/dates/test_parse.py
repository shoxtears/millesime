from datetime import date

from cases import TODAY
from hypothesis import given
from hypothesis import strategies as st

from millesime.dates import parse, resolve

_MONTHS = [
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
]


def _spelled(day: date) -> str:
    number = "1er" if day.day == 1 else str(day.day)
    return f"{number} {_MONTHS[day.month - 1]} {day.year}"


_FORMATS = (
    _spelled,
    lambda day: _spelled(day).upper(),
    lambda day: _spelled(day).replace(" ", "\u00a0"),
    lambda day: _spelled(day).replace(" ", "\u202f"),
    lambda day: f"{day.day}/{day.month}/{day.year}",
    lambda day: f"{day.day:02d}/{day.month:02d}/{day.year}",
    lambda day: f"{day.day:02d}.{day.month:02d}.{day.year}",
    lambda day: f"{day.day:02d}-{day.month:02d}-{day.year}",
    date.isoformat,
)
_CARRIERS = (
    "Quel était le taux au {} ?",
    "Pour un décès survenu le {}, quel abattement s'applique ?",
    "Au {}, que prévoit l'article 1990 ?",
    "Un exercice clos le {} relève de quel barème ?",
)


@given(
    day=st.dates(date(1900, 1, 1), date(2099, 12, 31)),
    written=st.sampled_from(_FORMATS),
    carrier=st.sampled_from(_CARRIERS),
)
def test_a_written_date_comes_back_unchanged(day, written, carrier) -> None:
    words = written(day)

    result = resolve(carrier.format(words), TODAY)

    assert result.dates == (day,)
    assert result.evidence == (words,)


def test_every_candidate_carries_its_span_role_and_rule() -> None:
    question = "La loi du 1er juillet 1901 s'appliquait-elle en 2009 ?"

    candidates = parse(question, TODAY).candidates

    assert [(c.role, c.date) for c in candidates] == [
        ("title", date(1901, 7, 1)),
        ("law", date(2009, 1, 1)),
    ]
    for candidate in candidates:
        assert question[candidate.start : candidate.end] == candidate.text
        assert candidate.rule


def test_impossible_date_is_not_read_as_a_month() -> None:
    assert resolve("Quel taux au 31 février 2015 ?", TODAY).kind == "missing"

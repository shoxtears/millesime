"""Month arithmetic and period bounds."""

import calendar
from datetime import date, timedelta
from typing import Literal

Precision = Literal["day", "month", "quarter", "semester", "year"]

_MONTHS_IN: dict[Precision, int] = {"month": 1, "quarter": 3, "semester": 6, "year": 12}


def add_months(day: date, months: int) -> date:
    """The same day `months` later, clamped to the end of a shorter month."""
    year, month = divmod(day.year * 12 + day.month - 1 + months, 12)
    return date(year, month + 1, min(day.day, calendar.monthrange(year, month + 1)[1]))


def period_end(start: date, precision: Precision) -> date:
    """The last day of the period that begins on `start`."""
    if precision == "day":
        return start
    return add_months(start, _MONTHS_IN[precision]) - timedelta(days=1)

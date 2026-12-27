"""The threshold of PREREG section 5, chosen on calibration, and the curve behind it.

The unit is the case: it is shown when any of its questions is shown, and an error when any
shown answer is.
"""

from collections.abc import Collection, Sequence

from pydantic import BaseModel

from millesime.abstain.gate import Gate, Row, stamp
from millesime.evals.stats import upper_bound

# At most 2% of shown cases wrong, compared in integers.
_CASES_PER_ERROR = 50


class Point(BaseModel, frozen=True):
    """What showing every answer scoring at least `threshold` gives.

    `coverage` is the shown share of answerable cases; `upper_bound` the one-sided 95%
    Clopper-Pearson bound on the error share.
    """

    threshold: float
    shown: int
    errors: int
    covered: int
    coverage: float
    error_share: float
    upper_bound: float


def curve(
    gate: Gate, rows: Sequence[Row], *, answerable: Collection[str] | None = None
) -> list[Point]:
    """One point per distinct score, strictest first.

    `rows` holds the answers the system gave, keyed by case. `answerable` names every
    answerable case, also those without a row; without it every case in `rows` counts.
    """
    cases = {case for _, _, case in rows} if answerable is None else set(answerable)
    scored = [
        (gate.score(features), error, case)
        for features, error, case in rows
        if not features.violations
    ]
    points: list[Point] = []
    for threshold in sorted({score for score, _, _ in scored}, reverse=True):
        wrong: dict[str, bool] = {}
        for score, error, case in scored:
            if score >= threshold:
                wrong[case] = wrong.get(case, False) or error
        shown, errors = len(wrong), sum(wrong.values())
        covered = len(wrong.keys() & cases)
        points.append(
            Point(
                threshold=threshold,
                shown=shown,
                errors=errors,
                covered=covered,
                coverage=covered / len(cases) if cases else 0.0,
                error_share=errors / shown,
                upper_bound=upper_bound(errors, shown),
            )
        )
    return points


def choose_threshold(
    gate: Gate, rows: Sequence[Row], *, answerable: Collection[str] | None = None
) -> Gate:
    """The highest coverage within 2% errors, the stricter of equals; else the strictest."""
    points = curve(gate, rows, answerable=answerable)
    if not points:
        raise ValueError("no shown answer without a violation: nothing to calibrate on")
    within = [p for p in points if p.errors * _CASES_PER_ERROR <= p.shown]
    chosen = max(within, key=lambda p: (p.covered, p.threshold)) if within else points[0]
    return stamp(gate.model_copy(update={"threshold": chosen.threshold}))

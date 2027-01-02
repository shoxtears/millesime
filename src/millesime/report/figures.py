"""What each figure shows, as data. `plot.py` draws it; the caption states n and the interval."""

from pathlib import Path

from pydantic import BaseModel

from millesime.abstain.gate import load_gate
from millesime.abstain.threshold import Point
from millesime.report.comparison import WITH_AMOUNT, arm_rows
from millesime.report.figure import Figure
from millesime.report.palette import STYLES
from millesime.report.results import Results
from millesime.report.roles import RoleError, Roles
from millesime.report.systems import STEPS


class Mark(BaseModel, frozen=True):
    series: str
    """A key of the palette."""
    x: float
    y: float
    x_range: tuple[float, float] | None = None
    y_range: tuple[float, float] | None = None
    filled: bool = True
    label: str = ""


class Line(BaseModel, frozen=True):
    series: str
    points: tuple[tuple[float, float], ...]


class Bar(BaseModel, frozen=True):
    """One horizontal stacked bar. Its parts are keys of `OUTCOMES` with their shares, or, in
    the figure `steps`, steps with their seconds."""

    row: int
    parts: tuple[tuple[str, float], ...]


class Spec(BaseModel, frozen=True):
    """A figure without marks, lines or bars is drawn as "not run"."""

    name: str
    title: str
    caption: str
    x_label: str
    y_label: str = ""
    rows: tuple[str, ...] = ()
    """Names of the positions 0, 1, ... of the y axis, top to bottom."""
    marks: tuple[Mark, ...] = ()
    lines: tuple[Line, ...] = ()
    bars: tuple[Bar, ...] = ()
    percent_x: bool = True
    percent_y: bool = False

    @property
    def empty(self) -> bool:
        return not self.marks and not self.lines and not self.bars


class _Curve(BaseModel):
    system: str
    gate_version: str
    threshold: float
    cases: int
    runs: tuple[str, ...]
    points: tuple[Point, ...]


def figure_specs(root: Path, results: Results, roles: Roles) -> list[Spec]:
    return [
        _recall(results),
        _ladder(results),
        _risk(root, results, roles),
        _cost(results),
        _comparison(results),
        _steps(results),
    ]


def _sides(figure: Figure) -> tuple[float, float] | None:
    if figure.interval is None or figure.value is None:
        return None
    low, high = figure.interval
    return (figure.value if low is None else low, figure.value if high is None else high)


def _recall(results: Results) -> Spec:
    sets = (("fiscalqa_original", "original", True), ("fiscalqa_masked", "masked", False))
    roles = [
        role
        for role in STYLES
        if any(f"recall.{name}.{role}.all.article@5" in results.figures for name, _, _ in sets)
    ]
    marks: list[Mark] = []
    sizes: dict[str, int] = {}
    for position, role in enumerate(roles):
        for name, word, filled in sets:
            figure = results.figures.get(f"recall.{name}.{role}.all.article@5")
            if figure is None or figure.value is None:
                continue
            sizes[word] = figure.n
            marks.append(
                Mark(
                    series=role,
                    x=figure.value,
                    y=position + (-0.15 if filled else 0.15),
                    x_range=_sides(figure),
                    filled=filled,
                    label=f"{100 * figure.value:.0f}% {word}",
                )
            )
    counted = ", ".join(
        f"{word} n = {sizes[word]} questions" if word in sizes else f"{word} not run"
        for _, word, _ in sets
    )
    return Spec(
        name="recall",
        title="Article recall@5 on FiscalQA",
        caption=f"Filled marks: original wording; hollow: article references removed. {counted}. "
        "Intervals: two-sided 95%, bootstrap over articles; none where all or none were found.",
        x_label="Gold article among the first 5",
        rows=tuple(roles),
        marks=tuple(marks),
    )


def _ladder(results: Results) -> Spec:
    categories = ("overall", "explicit_twin", "implicit_date", "comparison", "refusal", "dateless")
    h4 = results.verdicts.get("h4")
    series = [(s, f"system.test.{s}", s) for s in ("closed_book", "single_pass", "agent")]
    if h4 is not None:
        series.append(("final", f"safety.{h4['system']}", f"{h4['system']} with safety layer"))
    marks: list[Mark] = []
    drawn: list[str] = []
    for index, (style, prefix, name) in enumerate(series):
        found = False
        for position, category in enumerate(categories):
            key = "grounded" if category == "overall" else f"category.{category}"
            figure = results.figures.get(f"{prefix}.{key}")
            if figure is None or figure.value is None:
                continue
            found = True
            marks.append(
                Mark(
                    series=style,
                    x=figure.value,
                    y=position + 0.18 * (index - (len(series) - 1) / 2),
                    x_range=_sides(figure),
                    label=f"{100 * figure.value:.0f}%" if category == "overall" else "",
                )
            )
        if found:
            drawn.append(name)
    total = results.figures.get("system.test.single_pass.grounded")
    size = f"n = {total.n} test cases" if total else "Not run"
    return Spec(
        name="ladder",
        title="Grounded accuracy on Millesime-Bench test, by category",
        caption=f"{size}; series: {', '.join(drawn) or 'none'}. Intervals: two-sided 95% "
        "Clopper-Pearson.",
        x_label="Cases grounded",
        rows=categories if marks else (),
        marks=tuple(marks),
    )


def _risk(root: Path, results: Results, roles: Roles) -> Spec:
    lines: list[Line] = []
    marks: list[Mark] = []
    counted: list[str] = []
    listed = roles.systems.get("calibration", {})
    for system in ("single_pass", "agent"):
        path = root / "reports" / f"risk_coverage_{system}.json"
        if system not in listed or system not in roles.gates or not path.is_file():
            continue
        curve = _Curve.model_validate_json(path.read_bytes())
        if set(curve.runs) != set(listed[system]):
            raise RoleError(f"{path.name} was made from other runs than the listed calibration")
        if curve.gate_version != load_gate(root / roles.gates[system]).version:
            raise RoleError(f"{path.name} belongs to another gate than {roles.gates[system]}")
        lines.append(
            Line(series=system, points=tuple((p.coverage, p.error_share) for p in curve.points))
        )
        counted.append(f"{system}: n = {curve.cases} calibration cases")
        for point in curve.points:
            if point.threshold == curve.threshold:
                marks.append(
                    Mark(
                        series=system,
                        x=point.coverage,
                        y=point.error_share,
                        filled=False,
                        label=f"{system}: threshold",
                    )
                )
        coverage = results.figures.get(f"safety.{system}.coverage")
        errors = results.figures.get(f"safety.{system}.error_share")
        if coverage and errors and coverage.value is not None and errors.value is not None:
            marks.append(
                Mark(
                    series=system,
                    x=coverage.value,
                    y=errors.value,
                    y_range=_sides(errors),
                    label=f"{system}: test",
                )
            )
            counted.append(f"{system} on test: n = {errors.n} shown cases")
    return Spec(
        name="risk_coverage",
        title="Errors among shown answers against coverage",
        caption="Lines: calibration; hollow marks: the frozen threshold; filled marks: test. "
        f"{'; '.join(counted) or 'Not run'}. Bar on the test point: one-sided 95% "
        "Clopper-Pearson upper bound.",
        x_label="Answerable cases shown",
        y_label="Shown cases with an error",
        lines=tuple(lines),
        marks=tuple(marks),
        percent_y=True,
    )


def _cost(results: Results) -> Spec:
    h4 = results.verdicts.get("h4")
    series = [
        (s, f"cost.{s}.median_usd", f"system.test.{s}.grounded", s)
        for s in ("closed_book", "single_pass", "agent")
    ]
    if h4 is not None:
        winner = str(h4["system"])
        series.append(
            (
                "final",
                f"cost.{winner}.final.median_usd",
                f"safety.{winner}.grounded",
                f"{winner} with safety layer",
            )
        )
    marks: list[Mark] = []
    size = 0
    for style, cost_key, accuracy_key, name in series:
        cost, accuracy = results.figures.get(cost_key), results.figures.get(accuracy_key)
        if cost is None or accuracy is None or cost.value is None or accuracy.value is None:
            continue
        size = accuracy.n
        marks.append(
            Mark(series=style, x=cost.value, y=accuracy.value, y_range=_sides(accuracy), label=name)
        )
    return Spec(
        name="cost_accuracy",
        title="Grounded accuracy against median cost per case",
        caption=(f"n = {size} test cases" if size else "Not run")
        + ". Intervals: two-sided 95% Clopper-Pearson. Cost excludes the judge.",
        x_label="Median cost per case, USD",
        y_label="Cases grounded",
        marks=tuple(marks),
        percent_x=False,
        percent_y=True,
    )


def _comparison(results: Results) -> Spec:
    bars: list[Bar] = []
    size = 0
    rows = arm_rows(results.verdicts.get("h2"))
    for position, (_, arm) in enumerate(rows):
        parts: list[tuple[str, float]] = []
        for measure in WITH_AMOUNT:
            figure = results.figures.get(f"comparison.test.{arm}.{measure}")
            if figure is not None and figure.value is not None:
                parts.append((measure, figure.value))
                size = figure.n
        if parts:
            bars.append(Bar(row=position, parts=tuple(parts)))
    return Spec(
        name="comparison",
        title="Asked for an amount on a past date, what did each one show?",
        caption=(f"Share of {size} questions. " if size else "Not run. ")
        + "Exploratory: added after the test set was opened.",
        x_label="",
        rows=tuple(name for name, _ in rows) if bars else (),
        bars=tuple(bars),
    )


OTHER = "other"
# A step with less of a system's time than this is joined with the others like it.
_SMALL = 0.02
_STEP_SYSTEMS = (("single_pass", "Single search"), ("agent", "Agent"))


def _steps(results: Results) -> Spec:
    figures = results.figures
    bars: list[Bar] = []
    searched: list[str] = []
    shares: list[float] = []
    size = 0
    for position, (system, name) in enumerate(_STEP_SYSTEMS):
        parts: list[tuple[str, float]] = []
        rest: list[float] = []
        for step in STEPS:
            key = f"steps.test.{system}.{step}"
            part, mean = figures.get(key), figures.get(f"{key}.mean_s")
            if part is None or part.value is None or mean is None or mean.value is None:
                continue
            size = part.n
            if step == "search":
                shares.append(part.value)
                searched.append(f"{100 * part.value:.0f}% for the {name.lower()}")
            if part.value < _SMALL:
                rest.append(mean.value)
            else:
                parts.append((step, mean.value))
        if rest:
            parts.append((OTHER, sum(rest)))
        if parts:
            bars.append(Bar(row=position, parts=tuple(parts)))
    title = "Where the time of a question goes"
    sentences = ["Not run."]
    if bars:
        sentences = [
            f"Mean recorded seconds per question by step, n = {size} test questions. Steps under "
            f"{_SMALL:.0%} of a system's time are joined as other."
        ]
        mostly = len(shares) == len(_STEP_SYSTEMS) and min(shares) > 0.5
        if searched:
            sentences.append(f"Search is {' and '.join(searched)}.")
        if mostly:
            title = "Most of the time is search"
        with_it, without = (
            figures.get(f"search.dev.{word}_rerank.p50_s") for word in ("with", "without")
        )
        if with_it and without and with_it.value and without.value is not None:
            timed = (
                f"On development questions a search took a median of {with_it.value:.1f} s with "
                f"the reranker and {without.value:.2f} s without it"
            )
            if 1 - without.value / with_it.value >= 0.9:
                timed += ": nearly all of a search is the reranker"
                if mostly:
                    title += ", and nearly all of a search is the reranker"
            sentences.append(timed + ".")
    return Spec(
        name="steps",
        title=title,
        caption=" ".join(sentences),
        x_label="",
        rows=tuple(name for _, name in _STEP_SYSTEMS) if bars else (),
        bars=tuple(bars),
        percent_x=False,
    )

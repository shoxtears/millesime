"""Draws a `Spec` as SVG. The only module that touches matplotlib, which ships partial types."""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false

import io
import textwrap

from millesime.report.figures import Mark, Spec
from millesime.report.palette import GRID, INK, MUTED, OUTCOMES, STYLES, SURFACE

_WIDTH = 8.0


def svg(spec: Spec) -> str:
    """The same bytes for the same data: no date, no random ids, text kept as text.

    The surface is opaque, so the figure reads the same on a light and a dark page.
    """
    # Imported here: checking the report must not need the plotting library.
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    settings = {
        "svg.hashsalt": spec.name,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
    }
    height = 1.8 if spec.empty else max(4.0, 1.6 + 0.6 * len(spec.rows))
    height = 3.2 if spec.bars else height
    with matplotlib.rc_context(settings):
        figure = Figure(figsize=(_WIDTH, height), facecolor=SURFACE, layout="constrained")
        axes = figure.add_subplot()
        axes.set_title(spec.title, loc="left", color=INK)
        figure.supxlabel(
            "\n".join(textwrap.wrap(spec.caption, 110)), fontsize=8, color=MUTED, x=0.01, ha="left"
        )
        axes.set_facecolor(SURFACE)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        if spec.empty:
            axes.text(0.5, 0.5, "not run", ha="center", va="center", transform=axes.transAxes)
            axes.set_axis_off()
            axes.set_title(spec.title, loc="left", color=INK)
        elif spec.bars:
            # Room for the legend under the title, which names every row's colours.
            figure.suptitle(spec.title, x=0.01, ha="left", fontsize=11)
            axes.set_title("")
            axes.set_title("", loc="left")
            (_times if spec.name == "steps" else _bars)(axes, spec)
        else:
            axes.grid(color=GRID, linewidth=0.8)
            axes.set_axisbelow(True)
            axes.set_xlabel(spec.x_label)
            axes.set_ylabel(spec.y_label)
            if spec.rows:
                axes.set_yticks(range(len(spec.rows)), [r.replace("_", " ") for r in spec.rows])
                axes.set_ylim(len(spec.rows) - 0.5, -0.5)
            for line in spec.lines:
                xs, ys = zip(*line.points, strict=True)
                axes.plot(xs, ys, color=STYLES[line.series].colour, linewidth=2)
            for mark in spec.marks:
                _draw(axes, mark)
            axes.xaxis.set_major_formatter(
                PercentFormatter(1.0, decimals=0) if spec.percent_x else FuncFormatter(_usd)
            )
            if spec.percent_y:
                axes.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            axes.margins(x=0.12)
        out = io.StringIO()
        figure.savefig(out, format="svg", metadata={"Date": None, "Creator": None})
    return out.getvalue()


def _usd(value: float, position: int | None) -> str:
    return f"{value:.6f}"


# A share this wide holds its own percentage.
_INSIDE = 0.09
_SLIVER = 0.02
_WORDS = {"right": "right amount", "wrong": "wrong amount shown", "none": "no answer"}
_SHORT = {"right": "right", "wrong": "wrong", "none": "no answer"}


def _bars(axes: object, spec: Spec) -> None:
    """Stacked bars with their shares written on them; a narrow part is written beside the bar."""
    from matplotlib.axes import Axes
    from matplotlib.patches import Patch

    assert isinstance(axes, Axes)
    for bar in spec.bars:
        left, narrow = 0.0, list[str]()
        for name, share in bar.parts:
            colour = OUTCOMES[name]
            # The gap between two parts would cover a sliver, and a rare error has to be seen.
            sliver = share < _SLIVER
            axes.barh(
                bar.row,
                share,
                left=left,
                height=0.62,
                color=colour,
                edgecolor=SURFACE,
                linewidth=0 if sliver else 2,
                zorder=3 if sliver else 2,
            )
            if share >= _INSIDE:
                axes.text(
                    left + share / 2,
                    bar.row,
                    f"{100 * share:.0f}%",
                    ha="center",
                    va="center",
                    color=INK if name != "right" else SURFACE,
                    fontweight="bold",
                )
            else:
                narrow.append(f"{_SHORT[name]} {100 * share:.0f}%")
            left += share
        if narrow:
            axes.text(1.01, bar.row, ", ".join(narrow), va="center", fontsize=8, color=INK)
    for row in set(range(len(spec.rows))) - {bar.row for bar in spec.bars}:
        axes.text(0.01, row, "not run", va="center", color=MUTED)
    axes.set_yticks(range(len(spec.rows)), list(spec.rows))
    axes.set_ylim(len(spec.rows) - 0.4, -0.6)
    axes.set_xlim(0, 1.17)
    axes.set_xticks([])
    for side in ("bottom", "left"):
        axes.spines[side].set_visible(False)
    axes.tick_params(axis="y", length=0)
    axes.legend(
        handles=[Patch(color=OUTCOMES[name], label=word) for name, word in _WORDS.items()],
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncols=3,
        frameon=False,
        borderaxespad=0.2,
    )


_STEP_WORDS = {
    "resolve_date": "read the date",
    "plan": "plan",
    "search": "search and rerank",
    "judge_evidence": "judge the passages",
    "answer": "answer",
    "repair": "repair",
    "verify": "check",
    "other": "other",
}
# Slots of the validated palette, ordered so that neighbours stay apart.
_STEP_COLOURS = {
    "resolve_date": STYLES["bm25"].colour,
    "plan": STYLES["dense"].colour,
    "search": STYLES["single_pass"].colour,
    "judge_evidence": STYLES["static-dense"].colour,
    "answer": STYLES["agent"].colour,
    "other": OUTCOMES["none"],
}


def _times(axes: object, spec: Spec) -> None:
    """Stacked bars in seconds. A wide part says its step and its time, a narrower one its time,
    and what no part can hold stands beside the bar with the total."""
    from matplotlib.axes import Axes
    from matplotlib.patches import Patch

    assert isinstance(axes, Axes)
    longest = max(sum(seconds for _, seconds in bar.parts) for bar in spec.bars)
    for bar in spec.bars:
        left, beside = 0.0, list[str]()
        for name, seconds in bar.parts:
            axes.barh(
                bar.row,
                seconds,
                left=left,
                height=0.62,
                color=_STEP_COLOURS[name],
                edgecolor=SURFACE,
                linewidth=0 if seconds < _SLIVER * longest else 2,
            )
            word, time = _STEP_WORDS[name], f"{seconds:.1f} s"
            # A letter of the label takes about 1% of the longest bar.
            if seconds / longest >= 0.012 * len(word) + 0.02:
                text = f"{word}\n{time}"
            elif seconds / longest >= _INSIDE / 2:
                text = time
            else:
                text = ""
                if round(seconds, 1):
                    beside.append(f"{word} {time}")
            if text:
                axes.text(
                    left + seconds / 2,
                    bar.row,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=SURFACE if name == "search" else INK,
                    fontweight="bold",
                )
            left += seconds
        total = f"{left:.1f} s in all"
        if beside:
            total += f"\n{', '.join(beside)}"
        axes.text(left + 0.01 * longest, bar.row, total, va="center", fontsize=8, color=INK)
    axes.set_yticks(range(len(spec.rows)), list(spec.rows))
    axes.set_ylim(len(spec.rows) - 0.4, -0.6)
    axes.set_xlim(0, 1.2 * longest)
    axes.set_xticks([])
    for side in ("bottom", "left"):
        axes.spines[side].set_visible(False)
    axes.tick_params(axis="y", length=0)
    drawn = {name for bar in spec.bars for name, _ in bar.parts}
    axes.legend(
        handles=[
            Patch(color=colour, label=_STEP_WORDS[name])
            for name, colour in _STEP_COLOURS.items()
            if name in drawn
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncols=6,
        frameon=False,
        borderaxespad=0.2,
        fontsize=8,
        handlelength=1.2,
        columnspacing=1.0,
    )


def _draw(axes: object, mark: Mark) -> None:
    from matplotlib.axes import Axes

    assert isinstance(axes, Axes)
    style = STYLES[mark.series]
    errors: dict[str, list[list[float]]] = {}
    for name, sides, at in (("xerr", mark.x_range, mark.x), ("yerr", mark.y_range, mark.y)):
        if sides is not None:
            errors[name] = [[at - sides[0]], [sides[1] - at]]
    axes.errorbar(
        [mark.x],
        [mark.y],
        xerr=errors.get("xerr"),
        yerr=errors.get("yerr"),
        fmt=style.marker,
        color=style.colour,
        markerfacecolor=style.colour if mark.filled else SURFACE,
        markersize=8,
        capsize=2,
        linewidth=1.2,
    )
    if mark.label:
        axes.annotate(
            mark.label,
            (mark.x, mark.y),
            # A test point and a threshold can sit on each other.
            xytext=(6, -10 if mark.filled and mark.y_range else 4),
            textcoords="offset points",
            fontsize=8,
            color=INK,
        )

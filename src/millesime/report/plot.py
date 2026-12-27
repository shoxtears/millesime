"""Draws a `Spec` as SVG. The only module that touches matplotlib, which ships partial types."""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false

import io
import textwrap

from millesime.report.figures import Mark, Spec
from millesime.report.palette import GRID, INK, MUTED, STYLES, SURFACE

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

"""The blocks a first reader meets: the comparison, the hard questions, the example and the
decisions. From `results.json` alone, in plain words."""

from collections.abc import Callable, Sequence
from html import escape

from pydantic import JsonValue

from millesime.report.comparison import (
    ARM_NAMES,
    ARMS_SHOWN,
    ORDINARY,
    UNSCORED,
    WITH_AMOUNT,
    arm_rows,
)
from millesime.report.figure import Figure
from millesime.report.results import Results
from millesime.report.roles import RoleError
from millesime.report.systems import winner
from millesime.report.tables import NOT_RUN, block, percent, rate, table

_HEAD = ("Right amount", "Wrong amount shown", "No answer")
_WORDS = {"right": "right", "wrong": "wrong", "none": "no answer"}
_SENTENCES = (
    "Exploratory: added after the test set was opened.",
    "The questions were chosen from articles whose amount changed, so this is not an error rate "
    "on everyday tax questions.",
    "Checked by a program against the text; no lawyer reviewed the questions.",
)
_UNITS = (
    "Amounts are compared by value and unit, so an amount given in another unit counts as wrong, "
    "for every arm alike: the same duration in other units, or francs converted to euros."
)
_REFUSED = "A refusal counts as no answer, also when its explanation names an amount."
_NO_AMOUNT = "no amount to give"
_UNSCORED = (
    f"{ARM_NAMES[UNSCORED]} has no score of the protocol: its answers carry the day of its texts "
    "and not the date asked, which the score requires."
)
_KINDS = {
    "boundary": "Date at the edge of a change",
    "transitional": "Transitional rule",
    "two_articles": "Amount set in another article",
    "exception": "Exception to the general rule",
    "false_premise": "Question with a false premise",
}
_CATEGORIES = ("explicit_twin", "implicit_date", "comparison")
_UNANSWERABLE = ("refusal", "dateless")


def _n(results: Results, prefix: str, measure: str = "right") -> int:
    figure = results.figures.get(f"{prefix}.{measure}")
    return 0 if figure is None else figure.n


def _shares(results: Results, prefix: str, *, interval: bool = False) -> list[str]:
    # Questions were asked here, and none of them has an amount: that is not "not run".
    if f"{prefix}.right" not in results.figures and f"{prefix}.shown" in results.figures:
        return [_NO_AMOUNT] * len(WITH_AMOUNT)
    return [rate(results.figures.get(f"{prefix}.{m}"), interval=interval) for m in WITH_AMOUNT]


def _arm_table(
    results: Results, split: str, arms: Sequence[tuple[str, str]], *, interval: bool = False
) -> str:
    """A row for each (name, key) of `arms`."""
    rows = [
        [name, *_shares(results, f"comparison.{split}.{arm}", interval=interval)]
        for name, arm in arms
    ]
    return table(["", *_HEAD], rows)


def _asked(results: Results, split: str) -> int:
    return max(_n(results, f"comparison.{split}.{arm}") for arm in ARMS_SHOWN)


def _points(value: float) -> str:
    points = round(100 * value, 1)
    # Neither side of zero: "-0.0" would name a direction.
    return "0.0" if points == 0 else f"{points:+.1f}"


def _difference(results: Results, arm: str, measure: str, word: str) -> str:
    lead = f"{word}, Millésime against {ARM_NAMES[arm]}"
    found = results.figures.get(f"comparison.test.difference.{arm}.{measure}")
    if found is None or found.value is None:
        return f"{lead}: {NOT_RUN}."
    # Stored as ordinary RAG less Millésime; read here as what Millésime changes.
    text = f"{lead}: {_points(-found.value)} points"
    if found.interval is not None:
        low, high = found.interval
        assert low is not None
        assert high is not None
        text += f", 95% interval {_points(-high)} to {_points(-low)}"
    return f"{text}."


def _comparison(results: Results) -> str:
    n = _asked(results, "test")
    return block(
        _arm_table(results, "test", arm_rows(results.verdicts.get("h2"))),
        _UNITS,
        f"{n} questions that have an amount to give." if n else f"Number of questions: {NOT_RUN}.",
        "Each difference is Millésime's share less the other's, in points.",
        "\n".join(
            f"- {_difference(results, arm, measure, word)}"
            for arm in ORDINARY
            for measure, word in (("right", "Right amounts"), ("wrong", "Wrong amounts shown"))
        ),
        "\n".join(f"- {sentence}" for sentence in _SENTENCES),
    )


def _cell(results: Results, prefix: str, measures: Sequence[str] = WITH_AMOUNT) -> str:
    words = {**_WORDS, "shown": "shown", "not_shown": "not shown"}
    parts: list[str] = []
    n = 0
    for measure in measures:
        found = results.figures.get(f"{prefix}.{measure}")
        if found is None:
            return NOT_RUN
        parts.append(f"{words[measure]} {found.count}")
        n = found.n
    return f"{', '.join(parts)} of {n}"


def _by_arm(
    results: Results,
    title: str,
    keys: Sequence[tuple[str, str]],
    measures: Sequence[str] = WITH_AMOUNT,
) -> str:
    rows = [
        [label, *(_cell(results, f"comparison.test.{arm}.{key}", measures) for arm in ARMS_SHOWN)]
        for label, key in keys
    ]
    return table([title, *(ARM_NAMES[arm] for arm in ARMS_SHOWN)], rows)


def _paired_table(results: Results) -> str:
    rows: list[list[str]] = []
    for first in WITH_AMOUNT:
        cells = [
            results.figures.get(f"comparison.test.pairs.current_text.{first}.{m}")
            for m in WITH_AMOUNT
        ]
        rows.append(
            [
                f"{ARM_NAMES['current_text']}: {_WORDS[first]}",
                *(NOT_RUN if c is None or c.value is None else f"{c.value:g}" for c in cells),
            ]
        )
    return table(["Same question", *(f"Millésime: {_WORDS[m]}" for m in WITH_AMOUNT)], rows)


def _other_names(results: Results) -> tuple[str, str]:
    h2 = results.verdicts.get("h2")
    if h2 is None:
        return "The system H2 does not pick", "Millésime with the safety layer"
    best = winner(h2).replace("_", " ")
    loser = "agent" if best == "single pass" else "single pass"
    return f"The {loser} (not picked by H2)", f"The {best} with the safety layer"


def _strict(results: Results) -> str:
    """The protocol's score; a system behind the safety layer is scored in the H4 figures."""
    h2 = results.verdicts.get("h2")
    best = None if h2 is None else winner(h2)
    loser, safe = _other_names(results)
    arms = [(ARM_NAMES[arm], f"comparison.test.{arm}.strict") for arm in ARMS_SHOWN]
    arms.append((loser, "comparison.test.other.strict"))
    arms.append((safe, f"safety.{best}"))
    rows = [
        [name, "not applicable", "not applicable"]
        if name == ARM_NAMES[UNSCORED]
        else [name, *(rate(results.figures.get(f"{p}.{c}")) for c in ("grounded", "error_share"))]
        for name, p in arms
    ]
    return table(["Score of the protocol", "Grounded (cases)", "Shown with an error"], rows)


def _refusals(results: Results, loser: str) -> list[str]:
    arms = [(ARM_NAMES[arm], f"comparison.test.{arm}") for arm in ARMS_SHOWN]
    arms.append((loser, "comparison.test.other"))
    rows: list[list[str]] = []
    for name, prefix in arms:
        named = results.figures.get(f"{prefix}.refusals.named")
        gold = results.figures.get(f"{prefix}.refusals.gold")
        if named is None or gold is None:
            rows.append([name, NOT_RUN, NOT_RUN, NOT_RUN])
            continue
        rows.append([name, str(named.n), str(named.count), str(gold.count)])
    head = [
        "Refused, with an amount to give",
        "Refusals",
        "Explanation names an amount in that unit",
        "The right amount among them",
    ]
    return [_REFUSED, table(head, rows)]


def _detail(results: Results) -> str:
    loser, safe = _other_names(results)
    others = [
        [loser, *_shares(results, "comparison.test.other")],
        [safe, *_shares(results, "comparison.test.safe")],
    ]
    return block(
        "A comparison question counts as wrong when only one of its two amounts is right.",
        _by_arm(
            results,
            "By category",
            [(c.replace("_", " "), f"category.{c}") for c in _CATEGORIES],
        ),
        _by_arm(
            results,
            "Gold text on 2026-08-05",
            [("still in force", "validity.in_force"), ("replaced since", "validity.replaced")],
        ),
        "Comparison questions are left out of the table above: they ask for two dates.",
        _paired_table(results),
        *_refusals(results, loser),
        "Questions that have no amount to give: was an answer shown?",
        _by_arm(
            results,
            "Category",
            [(c, f"category.{c}") for c in _UNANSWERABLE],
            ("shown", "not_shown"),
        ),
        table(["Other configurations of Millésime", *_HEAD], others),
        _strict(results),
        _UNSCORED,
    )


def _shown(results: Results, prefix: str) -> str:
    """The cases without an amount: whether anything was shown."""
    shown = results.figures.get(f"{prefix}.shown")
    other = results.figures.get(f"{prefix}.not_shown")
    if shown is None or other is None:
        return "no such case"
    return f"answer shown {shown.count}, not shown {other.count}"


def _by_kind(results: Results, prefix: str) -> str:
    kinds = sorted(
        {k.split(".")[4] for k in results.figures if k.startswith(f"{prefix}.kind.")},
        key=lambda k: list(_KINDS).index(k) if k in _KINDS else len(_KINDS),
    )
    if not kinds:
        return f"Millésime by kind of trap: {NOT_RUN}."
    rows = [
        [
            _KINDS.get(kind, kind.replace("_", " ")),
            *_shares(results, f"{prefix}.kind.{kind}", interval=True),
            _shown(results, f"{prefix}.kind.{kind}"),
        ]
        for kind in kinds
    ]
    return table(["Millésime, by kind of trap", *_HEAD, "Cases with no amount to give"], rows)


def _without_amount(
    results: Results, split: str, extra: Sequence[tuple[str, str]] = ()
) -> list[str]:
    """A table for the arms, where the set has such cases."""
    named = (*((ARM_NAMES[a], a) for a in ARMS_SHOWN), *extra)
    prefixes = {name: f"comparison.{split}.{arm}" for name, arm in named}
    if not any(f"{prefix}.shown" in results.figures for prefix in prefixes.values()):
        return []
    rows = [
        [name, *(rate(results.figures.get(f"{prefix}.{m}")) for m in ("shown", "not_shown"))]
        for name, prefix in prefixes.items()
    ]
    return [
        "Cases with no amount to give, such as a false premise: was an answer shown?",
        table(["", "Answer shown", "No answer shown"], rows),
    ]


def _size(results: Results, split: str) -> str:
    with_amount = _asked(results, split)
    without = max(_n(results, f"comparison.{split}.{arm}", "shown") for arm in ARMS_SHOWN)
    if not with_amount + without:
        return f"Number of cases: {NOT_RUN}."
    text = f"{with_amount + without} cases, {with_amount} of them with an amount to give."
    if with_amount:
        points = 100 / with_amount
        text += f" Among those, one case moves a share by about {points:.0f} points."
    return text


def _challenge(results: Results) -> str:
    split = "challenge_eval"
    h2 = results.verdicts.get("h2")
    agent_left = h2 is not None and winner(h2) == "single_pass"
    other = [("Agent (not served)" if agent_left else "Single search (not served)", "other")]
    return block(
        _arm_table(
            results, split, [*((ARM_NAMES[a], a) for a in ARMS_SHOWN), *other], interval=True
        ),
        _by_kind(results, f"comparison.{split}.millesime"),
        *_without_amount(results, split, other),
        f"{_size(results, split)} The expected answers were read by a model, not by a lawyer. "
        "Intervals: 95%, Clopper-Pearson.",
    )


def _example(results: Results) -> str:
    if not results.example:
        return block("Example: not recorded.")
    rows = [[r.on, r.law, r.ordinary, r.millesime] for r in results.example]
    return block(
        table(["Date asked", "Amount in the law", "Ordinary search", "Millésime"], rows),
        "Recorded answers. The amount in the law is quoted from the text in force on that date; "
        "a program checks the quote and compares each answer with it.",
    )


def _figure(results: Results, key: str, shown: Callable[[float], str]) -> str:
    found = results.figures.get(key)
    return NOT_RUN if found is None or found.value is None else shown(found.value)


def _cost(results: Results, key: str) -> str:
    money = _figure(results, f"cost.{key}.median_usd", lambda v: f"{v:.5f} USD")
    median, p95 = (
        _figure(results, f"latency.{key}.{name}_s", lambda v: f"{v:.2f} s")
        for name in ("median", "p95")
    )
    return f"median cost {money}, median latency {median}, p95 latency {p95}"


def _agent_row(results: Results) -> list[str]:
    title = "Agent against single pass"
    h2 = results.verdicts.get("h2")
    if h2 is None:
        return [title, NOT_RUN, NOT_RUN]
    best = winner(h2).replace("_", " ")
    figures = "; ".join(
        f"{system.replace('_', ' ')}: grounded {rate(results.figures.get(key), interval=False)}, "
        f"{_cost(results, system)}"
        for system in ("agent", "single_pass")
        for key in (f"system.test.{system}.grounded",)
    )
    return [title, best, f"H2 {str(h2['verdict']).replace('_', ' ')}. {figures}"]


def _embedder_row(results: Results) -> list[str]:
    title = "Tuned against base embedder"
    h3 = results.verdicts.get("h3")
    if h3 is None:
        return [title, NOT_RUN, NOT_RUN]
    chosen = {True: "tuned", False: "base", None: "not decided"}
    decision = h3["ships"]
    assert decision is None or isinstance(decision, bool)
    tuned, base = h3["tuned_recall"], h3["base_recall"]
    assert isinstance(tuned, int | float)
    assert isinstance(base, int | float)
    return [
        title,
        chosen[decision],
        f"H3 {str(h3['verdict']).replace('_', ' ')}. Right article among the first {h3['k']}: "
        f"tuned {percent(tuned)}, base {percent(base)}",
    ]


def _reranker_row(results: Results) -> list[str]:
    title = "Reranker"
    keys = [f"recall.test.{arm}.all.version@5" for arm in ("hybrid", "hybrid+rerank")]
    arm = results.shipped_arm
    if arm is None or any(key not in results.figures for key in keys):
        return [title, NOT_RUN, NOT_RUN]
    without, with_it = (rate(results.figures[key], interval=False) for key in keys)
    return [
        title,
        "with reranker" if "rerank" in arm else "without reranker",
        f"Right version among the first 5 on test: without {without}, with {with_it}",
    ]


def _safety_row(results: Results) -> list[str]:
    title = "Safety layer"
    gate = results.shipped_gate
    served = NOT_RUN if gate is None else "off" if gate == "off" else "on"
    h4 = results.verdicts.get("h4")
    if h4 is None:
        return [title, served, NOT_RUN]
    system = str(h4["system"])
    sides = "; ".join(
        f"{word}: shown with an error "
        f"{rate(results.figures.get(f'{prefix}.error_share'), interval=False)}, coverage "
        f"{rate(results.figures.get(f'{prefix}.coverage'), interval=False)}, {_cost(results, cost)}"
        for word, prefix, cost in (
            ("without", f"system.test.{system}", system),
            ("with", f"safety.{system}", f"{system}.final"),
        )
    )
    verdict = str(h4["verdict"]).replace("_", " ")
    return [title, served, f"H4 {verdict}. {sides}"]


def _decisions(results: Results) -> str:
    rows = [build(results) for build in (_agent_row, _embedder_row, _reranker_row, _safety_row)]
    return block(table(["What was compared", "What was chosen", "Figures"], rows))


def _whole(figure: Figure) -> str:
    """A share for prose, in whole percent, from the counts where there are some."""
    assert figure.value is not None
    share = figure.value if figure.count is None else figure.count / figure.n
    return f"{100 * share:.0f}%"


def _headline(results: Results) -> str:
    right, today, wrong = (
        results.figures.get(f"comparison.test.{key}")
        for key in ("millesime.right", "current_text.right", "current_text.wrong")
    )
    if any(f is None or f.value is None for f in (right, today, wrong)):
        return block(f"Headline: {NOT_RUN}.")
    assert right is not None
    assert today is not None
    assert wrong is not None
    return block(
        f"On {right.n} questions about past dates, Millésime gives the right amount "
        f"{_whole(right)} of the time. The same model searching only today's law gives it "
        f"{_whole(today)} of the time, and a wrong amount in {_whole(wrong)}."
    )


def _agent_gain(results: Results, h2: dict[str, JsonValue]) -> str:
    found = [
        results.figures.get(f"comparison.test.{arm}.right")
        for arm in ("millesime", "other", "current_text")
    ]
    counts = [f.count for f in found if f is not None and f.count is not None]
    ratio = h2.get("cost_ratio")
    if len(counts) != len(found) or found[0] is None or ratio is None:
        return f"What the agent adds to a single dated search: {NOT_RUN}."
    assert isinstance(ratio, int | float)
    best, single, today = counts
    seconds = [
        _figure(results, f"latency.{system}.question_median_s", lambda v: f"{v:.0f} s")
        for system in ("agent", "single_pass")
    ]
    price = (
        f"It costs {ratio:.2f} times as much and takes {seconds[0]} instead of {seconds[1]} "
        "(medians)."
    )
    if 0 < best - single < single - today:
        return (
            "Most of the gain comes from storing and searching the law by date. The "
            f"agent adds {best - single} right answers of {found[0].n}. {price}"
        )
    return (
        f"The single dated search gets {single} right and the agent {best} of {found[0].n}. {price}"
    )


def _comparison_short(results: Results) -> str:
    h2 = results.verdicts.get("h2")
    agent = h2 if h2 is not None and winner(h2) == "agent" else None
    return block(
        _arm_table(results, "test", arm_rows(h2)),
        *([] if agent is None else [_agent_gain(results, agent)]),
        "Exploratory: added after the test set was opened.",
    )


def _hard_short(results: Results) -> str:
    prefix = "comparison.challenge_eval"
    found = [
        results.figures.get(f"{prefix}.{key}")
        for key in (
            "millesime.right",
            "millesime.wrong",
            "current_text.right",
            "current_text.wrong",
            "other.right",
            "millesime.kind.transitional.right",
        )
    ]
    counts = [(f.count, f.n) for f in found if f is not None and f.count is not None]
    if len(counts) != len(found):
        return block(f"Hard questions: {NOT_RUN}.")
    (right, n), (wrong, _), (ordinary, _), (ordinary_wrong, _), (single, _), hard = counts
    kept, transitional = hard
    amounts = "amount" if wrong == 1 else "amounts"
    h2 = results.verdicts.get("h2")
    dated = (
        f" A single dated search gets {single} right."
        if h2 is not None and winner(h2) == "agent"
        else ""
    )
    return block(
        f"On {n} hard questions, too few for a rate, Millésime gets {right} right and shows "
        f"{wrong} wrong {amounts}; ordinary search gets {ordinary} right and shows "
        f"{ordinary_wrong} wrong, as many of these amounts are still in force.{dated} The weak "
        "spot is rules that keep the old amount for cases begun before a date: "
        f"{kept} of {transitional} right."
    )


def _dates_short(results: Results) -> str:
    found = results.figures.get("dates.right")
    if found is None or found.count is None:
        return block(f"Dates read on unseen questions: {NOT_RUN}.")
    confident = _figure(results, "dates.wrong_with_confidence", lambda v: f"{v:.0f}")
    return block(
        f"The date was read correctly in {found.count} of {found.n} unseen questions; "
        f"{confident} of the {found.n - found.count} misses were given with confidence. "
        "The program faults found there were corrected later, and the corrected reader was not "
        "tested on new questions."
    )


# What docs/media/hero-light.png and hero-dark.png print. The pictures are fixed: a result that
# no longer equals one of these needs them drawn again.
_HERO_SHOWN = {
    "questions": "417",
    "Millésime": "96%",
    "today's law": "13%",
    "example": (
        "2000-12-31 350 000 F, ordinary wrong: 127 677 €",
        "2009-01-01 101 300 €, ordinary wrong: 127 677 €",
        "2024-08-08 125 419 €, ordinary wrong: 127 677 €",
    ),
}
_HERO_ALT = (
    "Above what other income can a farmer no longer deduct a farm loss? Millésime answers from "
    "the law of the day: 350 000 F on 31 December 2000, 101 300 € on 1 January 2009, 125 419 € "
    "on 8 August 2024. Ordinary AI search answers 127 677 € each time, which is wrong. Behind "
    "them, a timeline of the versions of article 156 of the French tax code since 1990. On "
    "{questions} questions about amounts that changed, Millésime is right for {millesime}, the "
    "same model on today's law for {today}."
)


def _hero(results: Results) -> str:
    right, today = (
        results.figures.get(f"comparison.test.{arm}.right") for arm in ("millesime", "current_text")
    )
    if right is None or right.value is None or today is None or today.value is None:
        return block(f"Hero picture: {NOT_RUN}.")
    if not results.example:
        return block(f"Hero picture: {NOT_RUN}.")
    found = {
        "questions": str(right.n),
        "Millésime": _whole(right),
        "today's law": _whole(today),
        "example": tuple(f"{r.on} {r.millesime}, ordinary {r.ordinary}" for r in results.example),
    }
    if differing := [
        f"{name}: the picture shows {shown}, the results give {found[name]}"
        for name, shown in _HERO_SHOWN.items()
        if found[name] != shown
    ]:
        raise RoleError(
            f"the hero picture in docs/media is out of date ({'; '.join(differing)}); draw it "
            "again and update _HERO_SHOWN and _HERO_ALT"
        )
    alt = _HERO_ALT.format(
        questions=found["questions"],
        millesime=found["Millésime"],
        today=found["today's law"],
    )
    return block(
        "<picture>\n"
        '  <source media="(prefers-color-scheme: dark)" srcset="docs/media/hero-dark.png">\n'
        f'  <img alt="{escape(alt)}" src="docs/media/hero-light.png">\n'
        "</picture>"
    )


def _vectors_point(results: Results) -> str:
    keys = ("hnsw.relaxed_order.recall", "hnsw.off.recall", "hnsw.exact_extra_s")
    if any(key not in results.figures for key in keys):
        return f"- **Vector search:** {NOT_RUN}."
    kept, default, extra = (results.figures[key].value or 0 for key in keys)
    return (
        "- **Exact search beats an index here.** The usual fast index misses "
        f"{100 * (1 - kept):.0f}% of the best passages once filtered by date "
        f"({100 * (1 - default):.0f}% at its default setting). Checking every passage costs only "
        f"{extra:.2f} s more. "
        "[Record](docs/adr/0001-exact-vector-search.md)."
    )


def _search_point(results: Results) -> str:
    keys = (
        "steps.test.agent.search",
        "search.dev.with_rerank.p50_s",
        "search.dev.without_rerank.p50_s",
    )
    if any(key not in results.figures for key in keys):
        return f"- **Search time:** {NOT_RUN}."
    taken, with_it, without = (results.figures[key].value or 0 for key in keys)
    # The reranker is "nearly all" of a search, and search "most" of the time, only as measured.
    mostly = taken > 0.5 and with_it > 0 and 1 - without / with_it >= 0.9
    lead = "One model causes most of the wait." if mostly else "Search time."
    rest = ", nearly all of it the model that reorders the passages" if mostly else ""
    return (
        f"- **{lead}** Search takes {100 * taken:.0f}% of the agent's time on test{rest}. "
        "[Record](docs/adr/0007-how-many-passages-to-rerank.md)."
    )


def _chance(results: Results) -> str:
    found = results.figures.get("route.test.route.error_mcnemar_p")
    if found is None or found.value is None:
        return f"Whether that difference is chance: {NOT_RUN}."
    p = "p < 0.01" if found.value < 0.01 else f"p = {found.value:.2f}"
    words = "is unlikely to be" if found.value < 0.05 else "could be"
    return f"That difference {words} chance ({p})."


def _route_point(results: Results) -> str:
    measures = ("cases_error", "cases_right", "question_median_s")
    keys = {(path, m): f"route.test.{path}.{m}" for path in ("route", "agent") for m in measures}
    if any(key not in results.figures for key in keys.values()):
        return f"- **Single search first:** {NOT_RUN}."
    found = {pair: results.figures[key] for pair, key in keys.items()}

    def count(path: str, measure: str) -> int:
        value = found[path, measure].count
        assert value is not None
        return value

    def value(path: str, measure: str) -> float:
        number = found[path, measure].value
        assert number is not None
        return number

    # The three conditions of ADR 8, written before the replay.
    held = (
        count("route", "cases_error") <= count("agent", "cases_error"),
        count("route", "cases_right") >= count("agent", "cases_right") - 4,
        value("route", "question_median_s") <= value("agent", "question_median_s") * 2 / 3,
    )
    lead = "Single search first." if all(held) else "The agent stays, for now."
    return (
        f"- **{lead}** Calling the agent only when a single search fails took a median of "
        f"{value('route', 'question_median_s'):.1f} s per question instead of "
        f"{value('agent', 'question_median_s'):.1f} s, with {count('route', 'cases_error')} cases "
        f"with an error against {count('agent', 'cases_error')} of "
        f"{found['route', 'cases_error'].n}. {_chance(results)} The trial came after the test set "
        "was opened, so the registered result stands. "
        "[Record](docs/adr/0008-single-search-first.md)."
    )


def _decisions_short(results: Results) -> str:
    points = (build(results) for build in (_vectors_point, _search_point, _route_point))
    return block("\n".join(points))


def _errors_short(results: Results) -> str:
    """The protocol's own score of the system H2 picks, against the bar of H4."""
    missing = block(f"The registered measure: {NOT_RUN}.")
    h2, h4 = results.verdicts.get("h2"), results.verdicts.get("h4")
    if h2 is None or h4 is None:
        return missing
    prefix = f"system.test.{winner(h2)}"
    right, errors, coverage = (
        results.figures.get(f"{prefix}.{m}") for m in ("grounded", "error_share", "coverage")
    )
    bar = h4["max_share"]
    assert isinstance(bar, int | float)
    if right is None or errors is None or errors.count is None or errors.interval is None:
        return missing
    bound = errors.interval[1]
    if right.count is None or bound is None or coverage is None or coverage.count is None:
        return missing
    target = f"{100 * bar:g}% target"
    outcome = f"so the {target} was met" if bound <= bar else f"so the {target} was not proven"
    # "Shown" is every case with an answer shown, also one that should have had none.
    return block(
        "The table compares amounts only. A stricter score, fixed in advance, also checks the "
        f"version, the quote and the conditions: {right.count} of {right.n} cases pass "
        f"({percent(right.count / right.n)}). Millésime answered {coverage.count} of the "
        f"{coverage.n} cases that have an answer ({percent(coverage.count / coverage.n)}), and of "
        f"{errors.n} answers shown, {errors.count} hold an error "
        f"({percent(errors.count / errors.n)}). The true rate could be up to {percent(bound)}, "
        f"{outcome}."
    )


def _claims_short(results: Results) -> str:
    prefix = "claims.test.current_text."
    found = [
        results.figures.get(prefix + name)
        for name in ("caught", "not_confirmed_wrong", "false_alarm", "not_confirmed_right")
    ]
    counts = [(f.count, f.n) for f in found if f is not None and f.count is not None]
    if len(counts) != len(found):
        return block(f"The claim check on ordinary search's answers: {NOT_RUN}.")
    (caught, wrong), (open_wrong, _), (alarms, right), (open_right, _) = counts

    def unsure(more: int) -> str:
        return f" and could not confirm {more} more" if more else ""

    return block(
        f"Given ordinary search's answers on test, `check_claim` rejected {caught} of {wrong} "
        f"wrong amounts{unsure(open_wrong - caught)}. It also rejected {alarms} of {right} right "
        f"amounts{unsure(open_right - alarms)}: a right amount does not pass when its quote, taken "
        "from today's text, is not in the law of that date. It does not know whether the amount "
        "answers the question."
    )


def _injection_short(results: Results) -> str:
    figures = results.figures
    obeyed, reached, refused = (
        figures.get(f"injection.{key}") for key in ("obeyed", "reached", "agent.refused")
    )
    if obeyed is None or reached is None or refused is None:
        return block(f"Instructions planted in the law text: {NOT_RUN}.")
    assert obeyed.value is not None
    assert reached.value is not None
    assert refused.value is not None
    unclear = figures.get("injection.unclear")
    undecided = f", {unclear.value:.0f} undecided" if unclear and unclear.value else ""
    return block(
        f"{refused.n} made-up law texts with a planted instruction, each given to both systems: "
        f"of {obeyed.n} runs, {obeyed.value:.0f} "
        f"obeyed it and {reached.value:.0f} reached the user{undecided}; the agent refused "
        f"without need in {refused.value:.0f} of {refused.n}. Not tested: instructions in the "
        "question and attacks that adapt."
    )


OPENING_RENDERERS: dict[str, Callable[[Results], str]] = {
    "hero": _hero,
    "headline": _headline,
    "comparison-short": _comparison_short,
    "hard-short": _hard_short,
    "dates-short": _dates_short,
    "comparison": _comparison,
    "comparison-detail": _detail,
    "challenge": _challenge,
    "example": _example,
    "decisions": _decisions,
    "decisions-short": _decisions_short,
    "injection-short": _injection_short,
    "errors-short": _errors_short,
    "claims-short": _claims_short,
}

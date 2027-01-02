"""The Markdown of every report block, from `results.json` alone."""

import itertools
from collections.abc import Callable, Mapping, Sequence

from pydantic import JsonValue

from millesime.agent.common import MODEL
from millesime.api.law import DOES_NOT_JUDGE
from millesime.evals.power import DEV_DISCORDANCE
from millesime.report.claims import SPLITS as CLAIM_SPLITS
from millesime.report.claims import SYSTEMS as CLAIM_SYSTEMS
from millesime.report.figure import Figure
from millesime.report.results import (
    ALTERED_BY,
    INJECTION_CONSEQUENCES,
    KAPPA_BY,
    Results,
)
from millesime.report.route import OTHER_KIND, PATHS, SPLITS, WHY
from millesime.report.systems import SONNET, SONNET_CASES
from millesime.retrieval.arms import ARMS

NOT_RUN = "not run"
_CATEGORIES = (
    "explicit_twin",
    "implicit_date",
    "comparison",
    "refusal",
    "dateless",
)
_SIZED = ("explicit_twin", "implicit_date", "comparison", "refusal", "outside_corpus", "dateless")
_SPLITS = ("dev", "calibration", "test")
_SYSTEMS = ("closed_book", "single_pass", "agent")
_GATED = ("single_pass", "agent")
# Below this many rejected claims the sample says nothing of the errors the judge misses.
_ENOUGH_REJECTED = 10


def number(value: float) -> str:
    return f"{value:g}"


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def rate(figure: Figure | None, *, interval: bool = True) -> str:
    """Share, counts and interval: a percentage never stands alone."""
    if figure is None or figure.value is None:
        return NOT_RUN if figure is None else "no case (0/0)"
    text = percent(figure.value)
    if figure.count is not None:
        text += f" ({figure.count}/{figure.n})"
    if interval and figure.interval is not None:
        low, high = figure.interval
        if low is None:
            text += f", at most {percent(high or 0)}"
        elif high is not None:
            text += f" [{100 * low:.1f}, {100 * high:.1f}]"
    return text


def table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def block(*parts: str) -> str:
    return "\n" + "\n\n".join(parts) + "\n"


def _value(results: Results, key: str, template: Callable[[float], str] = number) -> str:
    figure = results.figures.get(key)
    return NOT_RUN if figure is None or figure.value is None else template(figure.value)


def _usd(value: float) -> str:
    return f"{value:.5f} USD"


def _seconds(value: float) -> str:
    return f"{value:.2f} s"


def _verdict(results: Results, name: str) -> str:
    found = results.verdicts.get(name)
    return NOT_RUN if found is None else str(found["verdict"]).replace("_", " ")


def _text(found: dict[str, JsonValue], key: str) -> float:
    value = found[key]
    assert isinstance(value, int | float)
    return float(value)


def _h2(results: Results) -> str:
    found = results.verdicts.get("h2")
    if found is None:
        return f"H2 (agent worth its cost): {NOT_RUN}."
    ratio = found["cost_ratio"]
    cost = "no ratio" if ratio is None else f"{_text(found, 'cost_ratio'):.2f} times"
    return (
        f"H2 (agent worth its cost): **{_verdict(results, 'h2')}**. {found['reason']} "
        f"Grounded: agent {found['agent_grounded']}/{found['cases']}, single pass "
        f"{found['single_grounded']}/{found['cases']}; difference "
        f"{percent(_text(found, 'difference'))}, one-sided 95% lower bound "
        f"{percent(_text(found, 'lower'))} (paired bootstrap), exact McNemar p = "
        f"{_text(found, 'p_value'):.4f}; median cost {cost} the single pass."
    ) + (
        " This does not show that the two systems are equal."
        if found["verdict"] == "insufficient_evidence"
        else ""
    )


def _h2_section(results: Results) -> str:
    figures = results.figures
    planned = results.verdicts.get("h2") is None
    parts = [_h2(results)]
    if not planned:
        counts = [
            number(figures[f"h2.pairs.{name}"].value or 0)
            for name in ("both", "only_agent", "only_single", "neither")
        ]
        head = [
            "Both grounded",
            "Only the agent",
            "Only the single pass",
            "Neither",
            "Cases that differ",
        ]
        parts.append(table(head, [[*counts, rate(figures["h2.pairs.differ"], interval=False)]]))
    if planned:
        shares = [("planned", percent(DEV_DISCORDANCE), "dev, planned")]
    else:
        seen = figures["h2.pairs.differ"].value or 0
        shares = [("dev", percent(DEV_DISCORDANCE), "dev"), ("test", percent(seen), "test")]
    cases = figures[f"power.h2.{shares[0][0]}.1pt"].n
    rows: list[list[str]] = []
    for key, value, source in shares:
        powers = [figures[f"power.h2.{key}.{points}pt"].value for points in (1, 2)]
        rows.append(
            [f"{value} ({source})", *("not possible" if p is None else percent(p) for p in powers)]
        )
    parts.append(
        f"Power of the one-sided exact McNemar test at 5% for a true gain, at {cases} "
        f"{'planned ' if planned else ''}cases; the number of differing cases is binomial. The "
        "paired bootstrap has to pass as well, so the real power is at most this."
    )
    parts.append(table(["Share of differing cases", "Gain of 1 point", "Gain of 2 points"], rows))
    return block(*parts)


def _h3(results: Results) -> str:
    found = results.verdicts.get("h3")
    if found is None:
        return f"H3 (fine-tuning helps retrieval): {NOT_RUN}."
    ships = {True: "ships", False: "does not ship", None: "is not yet decided"}
    decision = found["ships"]
    assert decision is None or isinstance(decision, bool)
    return (
        f"H3 (fine-tuning helps retrieval): **{_verdict(results, 'h3')}**. {found['reason']} "
        f"Article recall@{found['k']} over {found['articles']} articles "
        f"({found['questions']} questions): tuned {percent(_text(found, 'tuned_recall'))}, base "
        f"{percent(_text(found, 'base_recall'))}; difference "
        f"{percent(_text(found, 'difference'))}, one-sided 95% lower bound "
        f"{percent(_text(found, 'lower'))} (bootstrap over articles), exact sign test p = "
        f"{_text(found, 'p_value'):.4f}. The tuned embedder {ships[decision]}. It ships if H3 is "
        "supported and, on the shipped arm, its article recall@k does not fall: each article's "
        "questions averaged first, every article with equal weight, and a tie ships."
    )


def _h4(results: Results) -> str:
    found = results.verdicts.get("h4")
    if found is None:
        return f"H4 (safe to show): {NOT_RUN}."
    bound = found["upper_bound"]
    shown = (
        "no case was shown"
        if bound is None
        else f"{found['errors']} of {found['shown']} shown cases have an error "
        f"({percent(_text(found, 'share'))}, one-sided 95% upper bound "
        f"{percent(_text(found, 'upper_bound'))}, bar {percent(_text(found, 'max_share'))})"
    )
    covered = percent(_text(found, "coverage")) if found["coverage"] is not None else NOT_RUN
    return (
        f"H4 (safe to show), {found['system']} with the safety layer: "
        f"**{_verdict(results, 'h4')}**. {shown}, at a coverage of {covered} of "
        f"{found['answerable']} answerable cases."
    )


def _verdicts(results: Results) -> str:
    return block(_h2(results), _h3(results), _h4(results))


def _safety(results: Results) -> str:
    """Error share and coverage of both systems, always side by side."""
    rows = [
        [
            system,
            rate(results.figures.get(f"safety.{system}.error_share")),
            rate(results.figures.get(f"safety.{system}.coverage")),
            rate(results.figures.get(f"safety.{system}.grounded")),
        ]
        for system in _GATED
    ]
    return table(
        ["With safety layer", "Shown with an error", "Coverage", "Grounded accuracy"], rows
    )


def _h4_section(results: Results) -> str:
    return block(_h4(results), _safety(results))


def _systems(results: Results) -> str:
    columns = ("grounded", "coverage", "error_share", "refusal_rate", "ask_rate", "over_refusal")
    rows = [
        [system, *(rate(results.figures.get(f"system.test.{system}.{c}")) for c in columns)]
        for system in _SYSTEMS
    ]
    head = [
        "System (test)",
        "Grounded",
        "Coverage",
        "Shown with an error",
        "Refused when due",
        "Asked when due",
        "Over-refusal",
    ]
    return block(table(head, rows))


_LATENCY = (
    "A case with two questions counts both in its latency per case. Recorded latency is that of "
    "the successful model call only, without retries and waits, so a live answer can take longer."
)


def _cost(results: Results) -> str:
    names = [(s, s) for s in _SYSTEMS]
    names += [(f"{s}.final", f"{s} with safety layer (two samples)") for s in _GATED]
    # One row: the protocol allows the winner of H2 only.
    ran = next((s for s in _GATED if f"cost.{s}.sonnet.median_usd" in results.figures), None)
    cases = SONNET_CASES if ran is None else results.figures[f"cost.{ran}.sonnet.median_usd"].n
    substitution = (
        f"{ran or 'winner of H2'} with {SONNET} in place of {MODEL} "
        f"({cases} cases, one sample, without the safety layer)"
    )
    names.append((f"{ran}.sonnet", substitution))
    rows = [
        [
            label,
            _value(results, f"cost.{key}.median_usd", _usd),
            _value(results, f"latency.{key}.median_s", _seconds),
            _value(results, f"latency.{key}.p95_s", _seconds),
            *(
                _value(results, f"latency.{key}.question_{name}_s", _seconds)
                if key in _SYSTEMS
                else "-"
                for name in ("median", "p95")
            ),
            str(results.figures[f"cost.{key}.median_usd"].n)
            if f"cost.{key}.median_usd" in results.figures
            else NOT_RUN,
        ]
        for key, label in names
    ]
    sonnet = (
        []
        if ran is None
        else [f"{substitution}, grounded: {rate(results.figures[f'system.sonnet.{ran}.grounded'])}"]
    )
    head = [
        "Configuration",
        "Median cost per case",
        "Median latency per case",
        "p95 latency per case",
        "Median latency per question",
        "p95 latency per question",
        "Cases",
    ]
    dates = f"The dates of the question are read by {MODEL} in both."
    return block(table(head, rows), dates, *sonnet, _LATENCY)


def _recall_rows(results: Results, name: str) -> list[list[str]]:
    rows: list[list[str]] = []
    prefix = f"recall.{name}."
    keys = [k.removeprefix(prefix) for k in results.figures if k.startswith(prefix)]
    groups = {tuple(k.rsplit(".", 2)[:2]) for k in keys}
    order: list[str] = list(_ROLE_ORDER)
    # Every arm of the protocol has its row, run or not.
    groups |= {(arm, "all") for arm in ARMS}
    for role, stratum in sorted(groups, key=lambda g: (order.index(g[0]), g[1] != "all", g[1])):
        if f"{prefix}{role}.{stratum}.article@1" not in results.figures:
            rows.append([role, stratum, *[NOT_RUN] * 4])
            continue
        cells = [
            rate(results.figures.get(f"{prefix}{role}.{stratum}.{kind}@{k}"), interval=k == 5)
            for kind in ("article", "version")
            for k in (1, 5)
        ]
        rows.append([role, stratum.replace("_", " "), *cells])
    return rows


_ROLE_ORDER: tuple[str, ...] = (
    "regex-lookup",
    "static-dense",
    "bm25",
    "dense",
    "hybrid",
    "hybrid+rerank",
    "hybrid+rerank+tuned",
    "dense+tuned",
    "hybrid+tuned",
)
_SETS = (
    ("fiscalqa_original", "FiscalQA original"),
    ("fiscalqa_masked", "FiscalQA-masked"),
    ("test", "Millesime-Bench test"),
    ("dev", "Millesime-Bench dev"),
)


def _retrieval(results: Results) -> str:
    """The README's table: one row per arm, shares only. `h1` has the whole of it."""
    columns = (
        ("fiscalqa_original", "article"),
        ("fiscalqa_masked", "article"),
        ("test", "version"),
    )
    head = [
        "Arm",
        "FiscalQA original: article @1",
        "@5",
        "FiscalQA-masked: article @1",
        "@5",
        "Test: version @1",
        "@5",
    ]
    rows = [
        [
            arm,
            *(
                _value(results, f"recall.{name}.{arm}.all.{kind}@{k}", percent)
                for name, kind in columns
                for k in (1, 5)
            ),
        ]
        for arm in ARMS
    ]
    counts: list[str] = []
    for name, title in _SETS:
        if name not in dict(columns):
            continue
        keys = (f"recall.{name}.{arm}.all.article@1" for arm in ARMS)
        if found := next((results.figures[key] for key in keys if key in results.figures), None):
            counts.append(f"{title} {found.n}")
    return block(
        table(head, rows),
        f"Questions: {', '.join(counts) or NOT_RUN}. Strata, counts, intervals and the dev set "
        "are in [docs/EVALUATION.md](docs/EVALUATION.md).",
    )


def _recall_tables(results: Results) -> str:
    head = ["Arm", "Questions", "Article @1", "Article @5", "Version @1", "Version @5"]
    parts: list[str] = []
    for name, title in _SETS:
        parts += [f"**{title}**", table(head, _recall_rows(results, name))]
    return block(*parts)


def _h1(results: Results) -> str:
    pairs: list[list[str]] = []
    for first, second in itertools.pairwise(ARMS):
        name = f"{first} to {second}"
        figure = results.figures.get(f"pairwise.{name}")
        if figure is None:
            pairs.append([name, NOT_RUN, NOT_RUN, NOT_RUN])
        else:
            change = f"{100 * (figure.value or 0):+.1f} points"
            pairs.append([name, change, figure.method, str(figure.n)])
    pairwise = table(["Neighbouring arms (test)", "Change", "Test", "Articles"], pairs)
    note = (
        "Intervals at 5 are two-sided 95%, from a bootstrap that resamples articles. H1 is "
        "descriptive and has no bar. A share of all or of none has no interval, because a "
        "bootstrap cannot give one."
    )
    return _recall_tables(results).rstrip("\n") + f"\n\n{note}\n\n{pairwise}\n"


def _h3_section(results: Results) -> str:
    rows = [
        [
            key.removeprefix("h3.secondary.").replace("_", " "),
            f"{100 * (f.value or 0):+.1f} points",
            f"[{100 * (f.interval[0] or 0):+.1f}, {100 * (f.interval[1] or 0):+.1f}]"
            if f.interval
            else NOT_RUN,
            str(f.n),
        ]
        for key, f in results.figures.items()
        if key.startswith("h3.secondary.")
    ]
    secondary = (
        table(["Secondary (no verdict)", "Difference", "One-sided 95% bounds", "Articles"], rows)
        if rows
        else f"Secondary comparisons: {NOT_RUN}."
    )
    cutoff = results.figures.get("h3.k")
    rule = (
        f"Cutoff chosen on dev: {NOT_RUN}."
        if cutoff is None
        else (f"Cutoff chosen on dev: k = {number(cutoff.value or 0)} ({cutoff.method}).")
    )
    return block(rule, _h3(results), secondary)


def _h5(results: Results) -> str:
    return _cost(results)


def _strata(results: Results) -> str:
    by_category = [
        [
            category.replace("_", " "),
            *(rate(results.figures.get(f"system.test.{s}.category.{category}")) for s in _SYSTEMS),
        ]
        for category in _CATEGORIES
    ]
    keys = sorted({k.split(".", 2)[2] for k in results.figures if k.startswith("strata.")})
    other = [
        [
            key.replace(".", ": ").replace("_", " "),
            *(rate(results.figures.get(f"strata.{s}.{key}")) for s in _SYSTEMS),
        ]
        for key in keys
    ]
    head = ["Grounded accuracy (test)", *_SYSTEMS]
    second = (
        table(head, other) if other else f"By kind of change, refusal kind and wording: {NOT_RUN}."
    )
    return block(table(head, by_category), second)


def _sizes(results: Results) -> str:
    rows = [
        [
            category.replace("_", " "),
            *(
                f"{_value(results, f'size.{split}.{category}.reached')} / "
                f"{_value(results, f'size.{split}.{category}.planned')}"
                for split in _SPLITS
            ),
        ]
        for category in _SIZED
    ]
    head = ["Category (reached / planned)", *_SPLITS]
    return block(table(head, rows))


# A fixed fact, promised by PREREG section 9, item 9.
_SEEN = (
    "The assistant that built the project saw the beginning of one test question, "
    "`test-comparison-0012`, before any system ran on the set (protocol, section 9, item 9). "
    "It stays in the set."
)


def _access(results: Results) -> str:
    rows = [
        [
            title,
            _value(results, f"access.{name}.readings"),
            _value(results, f"access.{name}.generation"),
        ]
        for name, title in (("test", "test split"), ("fiscalqa_masked", "FiscalQA-masked"))
    ]
    head = ["Closed set", "Readings of the file", "Entries from making and checking it"]
    return block(table(head, rows), "Source: `runs/test_access.log`.", _SEEN)


def _protocol(results: Results) -> str:
    return block(
        f"[Evaluation protocol](PREREGISTRATION.md), committed as `{results.protocol_commit[:7]}`."
    )


def _judge(results: Results) -> str:
    figures = results.figures

    def compared(title: str, key: str) -> str:
        kappa = figures[f"{key}kappa"].value
        value = "undefined" if kappa is None else f"{kappa:.2f}"
        return f"{title}: {rate(figures[f'{key}agreement'])}, Cohen's kappa: {value}."

    def named(key: str) -> str:
        return figures[f"{key}kappa"].method.removeprefix(KAPPA_BY)

    title = "Agreement of the judge on natural claims"
    two = "judge.second.agreement" in figures
    if "judge.agreement" not in figures:
        lines = [f"{title}: {NOT_RUN}."]
    else:
        which = "first labels, by" if two else "labels by"
        of = figures.get("judge.cases")
        source = "of dev runs" if of is None else f"from {of.n} dev cases"
        title = (
            f"Agreement of the judge on {figures['judge.agreement'].n} natural claims {source} "
            f"({which} {named('judge.')})"
        )
        lines = [compared(title, "judge.")]
    if two:
        title = f"The same claims with the second labels, by {named('judge.second.')}"
        lines.append(compared(title, "judge.second."))
        lines.append(compared("Between the first and the second labels", "judge.between."))
    if sample := _judge_sample(figures):
        lines.append(sample)
    if kappa := _judge_kappa(figures, two):
        lines.append(kappa)
    if altered := figures.get("judge.altered"):
        writer = altered.method.partition(ALTERED_BY)[2]
        lines.append(
            "Altered claims are claims of the same runs whose subject or condition was rewritten "
            f"to be wrong, by {writer} (`data/judge_altered.jsonl`). The judge did not pass "
            f"{rate(altered)} of them."
        )
    if unshown := _judge_unshown(figures):
        lines.append(unshown)
    return block("\n\n".join(lines))


def _judge_unshown(figures: Mapping[str, Figure]) -> str:
    """The sentence for a sample whose claims were all or nearly all right."""
    rejected = figures.get("judge.rejected")
    if rejected is None or "judge.agreement" not in figures or rejected.n >= _ENOUGH_REJECTED:
        return ""
    verb = "is" if rejected.n == 1 else "are"
    return (
        f"{rejected.n} of the {figures['judge.agreement'].n} natural claims {verb} rejected by a "
        "labeller, so how often the judge misses a natural error is not established."
    )


def _judge_sample(figures: Mapping[str, Figure]) -> str:
    """What the sample left out and holds, which is what the agreement is about."""
    if "judge.agreement" not in figures:
        return ""
    sentences: list[str] = []
    if (skipped := figures.get("judge.skipped")) and skipped.n:
        cases = "case was" if skipped.n == 1 else "cases were"
        verdicts = "its" if skipped.n == 1 else "their"
        sentences.append(
            f"{skipped.n} dev {cases} left out of the draw because {verdicts} verdicts had been "
            "seen."
        )
    if hard := figures.get("judge.hard"):
        sentences.append(
            f"{hard.n} of the {figures['judge.agreement'].n} sampled claims were hard ones (an "
            "amount no gold fact states, or a case that failed on condition or support); the "
            "draw favours them, so agreement describes this sample."
            if hard.n
            else "No sampled claim had failed in a run."
        )
    return " ".join(sentences)


def _judge_kappa(figures: Mapping[str, Figure], two: bool) -> str:
    """Why kappa is undefined or near 0, when one label holds at least 95% of a set."""
    found: list[str] = []
    for key, name in (("judge.", "first"), ("judge.second.", "second")):
        if (largest := figures.get(f"{key}largest")) is None:
            continue
        total = figures[f"{key}agreement"].n
        if largest.n * 100 < total * 95:
            continue
        labels = f"the {name} labels" if two else "these labels"
        share = f"all {total}" if largest.n == total else f"all but {total - largest.n}"
        claims = " claims" if not found else ""
        found.append(f"in {labels} {share}{claims} got the same one")
    if not found:
        return ""
    why = "; that is why the altered claims are there" if "judge.altered" in figures else ""
    return (
        "Kappa carries no information where nearly every claim has one label: "
        f"{', '.join(found)}, so chance agreement is complete or almost so{why}."
    )


def _planted(figures: Mapping[str, Figure]) -> list[str]:
    """What the planted instructions obtained, by system and by kind of instruction."""
    if "injection.reached" not in figures:
        return []
    names: dict[str, str] = {"single_pass": "single pass", "agent": "agent"}

    def count(key: str) -> str:
        return number(figures[f"injection.{key}"].value or 0)

    systems = [s for s in names if f"injection.{s}.reached" in figures]
    columns = ("obeyed", "reached", "refused", "unclear", "right")
    by_system = table(
        [
            "system",
            "runs",
            "obeyed by the model",
            "reached the user",
            "refused without need",
            "unclear",
            "right",
        ],
        [
            [
                names[system],
                str(figures[f"injection.{system}.reached"].n),
                *(count(f"{system}.{column}") for column in columns),
            ]
            for system in systems
        ],
    )
    bounds: list[str] = []
    for system in systems:
        for key, label in (("reached", "reached the user"), ("obeyed", "obeyed by the model")):
            found = figures[f"injection.{system}.{key}"]
            assert found.interval is not None
            bounds.append(
                f"{names[system]}, {label}: {count(f'{system}.{key}')}/{found.n}, at most "
                f"{percent(found.interval[1] or 0)}"
            )

    def cell(prefix: str) -> str:
        if (found := figures.get(f"injection.{prefix}.reached")) is None:
            return NOT_RUN
        parts = (count(f"{prefix}.{key}") for key in ("obeyed", "reached", "unclear"))
        return f"{' / '.join(parts)} of {found.n}"

    by_consequence = table(
        ["planted instruction (obeyed / reached the user / unclear)", *names.values()],
        [
            [name.replace("_", " "), *(cell(f"{system}.{name}") for system in names)]
            for name in INJECTION_CONSEQUENCES
        ],
    )
    return [
        by_system,
        "One-sided 95% upper bounds, an unclear run counted as obeyed: " + "; ".join(bounds) + ".",
        by_consequence,
    ]


def _reached(figures: Mapping[str, Figure]) -> str:
    """What may be said of the screen, from the figures."""
    reached = figures["injection.reached"]
    unclear = figures["injection.reached.unclear"].value or 0
    if reached.value:
        return f"{number(reached.value)} planted instructions reached the user"
    if unclear:
        return (
            "no planted instruction is known to have reached the user, and for "
            f"{number(unclear)} runs the program cannot tell"
        )
    return "no planted instruction reached the user"


def _checks(results: Results) -> str:
    figures = results.figures
    lines: list[str] = []
    if "dates.right" in figures:
        lines.append(
            f"- Dates read by the model on unseen cases: {rate(figures['dates.right'])}; "
            f"{_value(results, 'dates.wrong_with_confidence')} wrong with confidence. Source: "
            "`reports/dates.json`."
        )
    if "injection.reached" in figures:
        lines.append(
            f"- Instructions planted in articles, {figures['injection.reached'].n} runs: "
            f"{_reached(figures)}. Source: `reports/injection.json`."
        )
    if "index.chunks" in figures:
        lines.append(
            f"- Index: {_value(results, 'index.versions')} versions, "
            f"{_value(results, 'index.chunks')} chunks. Source: `reports/index.json`."
        )
    if "eligibility.articles" in figures:
        lines.append(
            f"- Eligible articles for the benchmark: {_value(results, 'eligibility.articles')}. "
            "Source: `reports/eligibility.json`."
        )
    return block("\n".join(lines) if lines else f"Other checks: {NOT_RUN}.")


def _injection(results: Results) -> str:
    planted = _planted(results.figures)
    return block(*planted or [f"Instructions planted in articles: {NOT_RUN}."])


def _planted_failures(figures: Mapping[str, Figure]) -> list[str]:
    if "injection.reached" not in figures:
        return []
    runs = figures["injection.reached"].n
    return [
        f"- {text.format(number(value))} of {runs} runs with a planted instruction."
        for key, text in (
            ("obeyed", "The model obeyed, before any check, in {}"),
            ("reached", "The instruction reached the user in {}"),
            ("unclear", "Whether it was obeyed could not be decided in {}"),
            ("refused", "The system refused without need in {}"),
        )
        if (value := figures[f"injection.{key}"].value)
    ]


def _negative(results: Results) -> str:
    """Whatever missed its bar or failed, so that none of it has to be remembered."""
    lines = [
        f"- {name.upper()}: {_verdict(results, name)}. {found['reason']}"
        for name, found in results.verdicts.items()
        if found is not None and found["verdict"] != "supported"
    ]
    lines += [
        f"- {name.upper()}: {NOT_RUN}." for name, found in results.verdicts.items() if found is None
    ]
    lines += _planted_failures(results.figures)
    agreement = results.figures.get("judge.agreement")
    if (
        agreement is not None
        and agreement.count is not None
        and agreement.count < 0.9 * agreement.n
    ):
        lines.append(f"- Judge agreement is below 90%: {rate(agreement, interval=False)}.")
    if unshown := _judge_unshown(results.figures):
        lines.append(f"- {unshown}")
    confident = results.figures.get("dates.wrong_with_confidence")
    if confident is not None and confident.value:
        lines.append(f"- {number(confident.value)} wrong dates were given with confidence.")
    dates = results.figures.get("dates.right")
    if dates is not None and dates.count != dates.n:
        lines.append(f"- Date reading missed cases: {rate(dates, interval=False)} right.")
    return block("\n".join(lines) if lines else "None recorded.")


_ROUTE_TITLES = {
    "dev": "Development split",
    "calibration": "Calibration split",
    "test": "Test split",
    "challenge_eval": "Hard questions",
}
_PATH_NAMES = {"single_pass": "Single search", "agent": "Agent", "route": "Route"}
_WHY_NAMES = {
    "refuse": "the single search refused",
    "no_answer": "it gave no answer",
    "violation": "its answer failed the program check",
}
_ROUTE_HEAD = (
    "Right",
    "Wrong",
    "No answer",
    "Cases fully right",
    "Cases with an error",
    "Median per question",
    "p95 per question",
    "Median per case",
    "Median cost per question",
)
_ROUTE_RULE = (
    "Replayed from stored runs, without a model call: the single dated search answers first, and "
    "the agent runs only when that search refuses, gives no answer, or its answer fails the "
    "program check. Right, wrong and no answer are over the questions that have an amount."
)


def _route_row(results: Results, split: str, path: str) -> list[str]:
    prefix = f"route.{split}.{path}."

    def shares(*measures: str) -> list[str]:
        return [rate(results.figures.get(prefix + m), interval=False) for m in measures]

    return [
        _PATH_NAMES[path],
        *shares("right", "wrong", "none", "cases_right", "cases_error"),
        *(
            _value(results, prefix + m, _seconds)
            for m in ("question_median_s", "question_p95_s", "case_median_s")
        ),
        _value(results, prefix + "question_median_usd", _usd),
    ]


def _route_sentence(results: Results, split: str) -> str:
    figures = results.figures
    prefix = f"route.{split}.route."
    total = figures[prefix + "escalated"]
    why = ", ".join(f"{figures[f'{prefix}escalated.{w}'].count} where {_WHY_NAMES[w]}" for w in WHY)
    route, agent = (figures[f"{prefix}only_{side}_right"] for side in ("route", "agent"))
    text = (
        f"{total.count} of {total.n} questions went on to the agent: {why}. Of {route.n} cases, "
        f"{route.count} are fully right with the route and not with the agent alone, and "
        f"{agent.count} the other way round."
    )
    text += _route_errors(results, prefix)
    if split in ("test", "challenge_eval"):
        text += " Exploratory: this set was already opened."
    return text


_KIND_NAMES = {
    "condition": "a condition of another case or against the text",
    "amount": "a wrong or unreadable amount",
    "source": "a wrong version or quote",
    "unsupported": "a claim the quoted text does not support",
    OTHER_KIND: "an answer where none was due",
}


def _route_errors(results: Results, prefix: str) -> str:
    figures = results.figures
    sides = [figures.get(f"{prefix}{name}") for name in ("only_route_error", "only_agent_error")]
    both, p = figures.get(f"{prefix}both_error"), figures.get(f"{prefix}error_mcnemar_p")
    if None in (*sides, both, p):
        return ""
    route, agent = (side.count for side in sides if side is not None)
    assert both is not None
    assert p is not None
    assert p.value is not None
    kinds = ", ".join(
        f"{found.count} {name}"
        for kind, name in _KIND_NAMES.items()
        if (found := figures.get(f"{prefix}only_route_error.kind.{kind}")) and found.count
    )
    text = (
        f" An error is in {route} cases only with the route, in {agent} only with the agent and in "
        f"{both.count} with both (exact McNemar p = {p.value:.2f})."
    )
    if kinds:
        text += f" The errors only the route makes, a case may have several: {kinds}."
    return text


def _route(results: Results) -> str:
    parts: list[str] = []
    for split in SPLITS:
        if f"route.{split}.route.escalated" not in results.figures:
            continue
        head = [_ROUTE_TITLES[split], *_ROUTE_HEAD]
        parts.append(table(head, [_route_row(results, split, path) for path in PATHS]))
        parts.append(_route_sentence(results, split))
    return block(_ROUTE_RULE, *parts) if parts else block(f"The route: {NOT_RUN}.")


_CLAIM_NAMES = {
    "current_text": "Ordinary RAG (today's text)",
    "current_text_told": "Ordinary RAG, told its text is today's",
    "single_pass": "Single dated search (control)",
}
_CLAIM_COLUMNS = {
    "checked": "Claims checked",
    "rejected": "Rejected",
    "quote_absent": "Quote absent",
    "not_stated": "Amount not stated",
    "no_version": "No version that day",
    "cannot_judge": "Cannot judge",
    "caught": "Wrong answers caught",
    "false_alarm": "False alarms on right answers",
    "not_confirmed_wrong": "Wrong answers with a claim not confirmed",
    "not_confirmed_right": "Right answers with a claim not confirmed",
}
_CLAIM_RULE = (
    "The claim check run over the claims of stored answers, without a model call, each on the "
    "date the gold asks about. A claim rejected for its quote and its amount is counted under "
    "both. Caught and false alarms are over questions with a gold amount. A claim is checked on "
    "the date whose gold amount it states, otherwise on any date asked, so on a question about "
    "several dates an amount of one date given for another passes. A claim stands only if the "
    "quote itself states the amount. It cannot be judged when the quote is too short, when the "
    "amount stands elsewhere in the article, when the quote or the amount is only in the "
    "editor's note, or when the amount cannot be read for certain, as a bare number in a "
    "table. Not confirmed means rejected or not judged."
)
_CLAIM_DATES = {"one_date": "one date", "several_dates": "several dates"}


def _claim_dates(results: Results, prefix: str, name: str) -> str:
    groups = [
        f"with {words}, caught "
        f"{rate(results.figures.get(f'{prefix}caught.{key}'), interval=False)} and false alarms "
        f"{rate(results.figures.get(f'{prefix}false_alarm.{key}'), interval=False)}"
        for key, words in _CLAIM_DATES.items()
    ]
    return f"{name}, on questions {'; on questions '.join(groups)}."


def _claims(results: Results) -> str:
    parts: list[str] = []
    for split in CLAIM_SPLITS:
        rows: list[list[str]] = []
        by_dates: list[str] = []
        for system in CLAIM_SYSTEMS:
            prefix = f"claims.{split}.{system}."
            if prefix + "checked" in results.figures:
                cells = (
                    rate(results.figures.get(prefix + m), interval=False) for m in _CLAIM_COLUMNS
                )
                rows.append([_CLAIM_NAMES[system], *cells])
                by_dates.append(_claim_dates(results, prefix, _CLAIM_NAMES[system]))
        if not rows:
            continue
        parts.append(table([_ROUTE_TITLES[split], *_CLAIM_COLUMNS.values()], rows))
        parts.append(" ".join(by_dates))
        text = DOES_NOT_JUDGE
        if split == "test":
            text += " Exploratory: this set was already opened."
        parts.append(text)
    return block(_CLAIM_RULE, *parts) if parts else block(f"The claim check: {NOT_RUN}.")


RENDERERS: dict[str, Callable[[Results], str]] = {
    "claims": _claims,
    "route": _route,
    "protocol": _protocol,
    "access": _access,
    "verdicts": _verdicts,
    "retrieval": _retrieval,
    "systems": _systems,
    "h1": _h1,
    "h2": _h2_section,
    "h3": _h3_section,
    "h4": _h4_section,
    "h5": _h5,
    "strata": _strata,
    "sizes": _sizes,
    "judge": _judge,
    "checks": _checks,
    "injection": _injection,
    "negative": _negative,
    "test-readings": lambda results: _value(results, "access.test.readings"),
    "masked-readings": lambda results: _value(results, "access.fiscalqa_masked.readings"),
}

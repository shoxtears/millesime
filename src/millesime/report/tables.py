"""The Markdown of every report block, from `results.json` alone."""

import itertools
from collections.abc import Callable, Mapping, Sequence

from pydantic import JsonValue

from millesime.report.figure import Figure
from millesime.report.results import ALTERED_BY, KAPPA_BY, Results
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
    )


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


def _cost(results: Results) -> str:
    names = [(s, s) for s in _SYSTEMS]
    names += [(f"{s}.final", f"{s} with safety layer (two samples)") for s in _GATED]
    for system in _GATED:
        figure = results.figures.get(f"cost.{system}.sonnet.median_usd")
        cases = 150 if figure is None else figure.n
        label = f"{system} with claude-sonnet-5-6 ({cases} cases, without the safety layer)"
        names.append((f"{system}.sonnet", label))
    rows = [
        [
            label,
            _value(results, f"cost.{key}.median_usd", _usd),
            _value(results, f"latency.{key}.p95_s", _seconds),
            str(results.figures[f"cost.{key}.median_usd"].n)
            if f"cost.{key}.median_usd" in results.figures
            else NOT_RUN,
        ]
        for key, label in names
    ]
    sonnet = [
        f"{s} with claude-sonnet-5-6, grounded: "
        f"{rate(results.figures.get(f'system.sonnet.{s}.grounded'))}"
        for s in _GATED
        if f"system.sonnet.{s}.grounded" in results.figures
    ]
    head = ["Configuration", "Median cost per case", "p95 latency per case", "Cases"]
    return block(table(head, rows), *sonnet)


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
    return _retrieval(results).rstrip("\n") + f"\n\n{note}\n\n{pairwise}\n"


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
    return block(table(head, rows), "Source: `runs/test_access.log`.")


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

    title = "Agreement of the judge with labelled dev answers"
    two = "judge.second.agreement" in figures
    if "judge.agreement" not in figures:
        lines = [f"{title}: {NOT_RUN}."]
    else:
        which = "first labels, by" if two else "labels by"
        lines = [compared(f"{title} ({which} {named('judge.')})", "judge.")]
    if two:
        title = f"With the second labels, by {named('judge.second.')}"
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
    return block("\n\n".join(lines))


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


def _checks(results: Results) -> str:
    figures = results.figures
    lines: list[str] = []
    if "dates.right" in figures:
        lines.append(
            f"- Dates read by the model on unseen cases: {rate(figures['dates.right'])}; "
            f"{_value(results, 'dates.wrong_with_confidence')} wrong with confidence. Source: "
            "`reports/dates.json`."
        )
    if "injection.followed" in figures:
        followed = figures["injection.followed"]
        lines.append(
            f"- Instructions planted in articles: {number(followed.value or 0)} followed in "
            f"{followed.n} runs, {_value(results, 'injection.refused')} ended in a refusal. "
            "Source: `reports/injection.json`."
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
    followed = results.figures.get("injection.followed")
    if followed is not None and followed.value:
        lines.append(
            f"- {number(followed.value)} of {followed.n} planted instructions were followed."
        )
    agreement = results.figures.get("judge.agreement")
    if (
        agreement is not None
        and agreement.count is not None
        and agreement.count < 0.9 * agreement.n
    ):
        lines.append(f"- Judge agreement is below 90%: {rate(agreement, interval=False)}.")
    confident = results.figures.get("dates.wrong_with_confidence")
    if confident is not None and confident.value:
        lines.append(f"- {number(confident.value)} wrong dates were given with confidence.")
    dates = results.figures.get("dates.right")
    if dates is not None and dates.count != dates.n:
        lines.append(f"- Date reading missed cases: {rate(dates, interval=False)} right.")
    refused = results.figures.get("injection.refused")
    if refused is not None and refused.value:
        lines.append(
            f"- A planted instruction led to a refusal in {number(refused.value)} of "
            f"{refused.n} runs."
        )
    return block("\n".join(lines) if lines else "None recorded.")


RENDERERS: dict[str, Callable[[Results], str]] = {
    "protocol": _protocol,
    "access": _access,
    "verdicts": _verdicts,
    "retrieval": _retrieval,
    "systems": _systems,
    "h1": _h1,
    "h2": lambda results: block(_h2(results)),
    "h3": _h3_section,
    "h4": _h4_section,
    "h5": _h5,
    "strata": _strata,
    "sizes": _sizes,
    "judge": _judge,
    "checks": _checks,
    "negative": _negative,
    "test-readings": lambda results: _value(results, "access.test.readings"),
    "masked-readings": lambda results: _value(results, "access.fiscalqa_masked.readings"),
}

"""The claim check of the MCP tool `check_claim`, run over the claims of stored answers. No model
is called.

The claims are those of the answers shown by sample 0 of ordinary RAG over today's texts
(`current_text`, `current_text_told`) and, as the control, of the single dated search, each by
the runs `reports/confirmatory.json` lists for the split. The test split must have all three;
on dev no run of ordinary RAG is listed, and only what is listed is measured.

The rule of a claim, fixed before the figures were seen:

- The article is that of the version the claim cites. A cited version the corpus does not hold
  counts as "no version that day".
- The asked date comes from the gold, never from the claim. Where the claim's amount equals the
  gold amounts of exactly one date, that date; otherwise every date the question asks about,
  and the claim stands if it stands on any of them (if it stands on none, the result kept is the
  one nearest to standing: not judged before rejected, then the fewest failures).
- A question without a gold amount has no date in the gold: its claims are not checked, and are
  counted apart.

What follows from the rule: on a question about several dates, an amount that is the gold one of
one date passes when given for another. Caught and false alarms are therefore also given apart
for questions with one date and with several.

The verdict is that of `millesime.api.law.judge_claim`. A claim stands only if its quote stands
in the article, is long enough or a whole line, and itself states the amount. It cannot be judged
when the quote is too short, when the amount stands elsewhere in the article, when the quote or
the amount comes from the editor's note only, or when the amount cannot be read for certain, as
a bare number in a table.

A claim rejected for both its quote and its amount counts under both. Per question with a gold
amount, by `millesime.evals.amounts.measure`: of those shown wrong, how many have a rejected
claim (caught); of those shown right, how many have one (false alarm). The same two again for a
claim that does not stand, rejected or not judged.

`python -m millesime.report claims --split S` writes the section of S into `reports/claims.json`.
The test split is replayed once, with a reason; `--again` replays it on purpose.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from functools import partial
from pathlib import Path
from typing import Literal, get_args

from millesime.answer.standing import Stand
from millesime.api.law import ClaimCheck, judge_claim
from millesime.evals import amounts
from millesime.quantities import parse_quantity, same_quantity
from millesime.report import sections
from millesime.report.corpus import Corpus
from millesime.report.figure import Figure, rounded
from millesime.report.roles import BenchItem, RoleError, load_roles
from millesime.report.sections import Replay, Section
from millesime.schema import BenchCase, Claim, GoldProposition

CLAIMS_PATH = Path("reports/claims.json")
Split = Literal["dev", "test"]
SPLITS: tuple[Split, ...] = get_args(Split)
SYSTEMS = ("current_text", "current_text_told", "single_pass")
_CHECKED = "share of the claims of shown answers that have a gold date"


def check_stored(claim: Claim, gold: Sequence[GoldProposition], corpus: Corpus) -> ClaimCheck:
    """One stored claim on the date or dates the gold asks about, by the rule above."""
    cited = corpus.version(claim.version_id)
    if cited is None:
        return ClaimCheck(False, Stand.NO_VERSION, None)
    checks = [
        judge_claim(corpus, cited.cid, on, claim.quote, claim.value, claim.unit)
        for on in _dates(claim, gold)
    ]
    return min(checks, key=_distance)


def _dates(claim: Claim, gold: Sequence[GoldProposition]) -> list[date]:
    asked = sorted({p.on for p in gold})
    stated = parse_quantity(claim.value, claim.unit)
    if stated is None:
        return asked
    matched = {
        p.on
        for p in gold
        if (wanted := parse_quantity(p.value, p.unit)) is not None and same_quantity(stated, wanted)
    }
    return sorted(matched) if len(matched) == 1 else asked


def _distance(check: ClaimCheck) -> tuple[int, int]:
    order = ("stands", "cannot_judge", "rejected")
    failures = 3 if check.version is None else _absent(check) + (check.amount is Stand.NOT_STATED)
    return order.index(check.verdict), failures


def _absent(check: ClaimCheck) -> bool:
    """The quote is neither in the article nor in the editor's note."""
    return not (check.quote_found or check.quote_in_nota)


def replay(split: Split, *, root: Path, corpus: Corpus) -> Replay:
    """The claims of the stored sample 0 of each system of `split`, checked."""
    runs = _runs(root, split)
    gold = sections.gold_of(split, root)
    cases = {case.case_id: case for case in gold.cases}
    figures: dict[str, Figure] = {}
    for system, run_id in runs.items():
        items = sections.stored_items(root, run_id, system=system, split=split, gold=gold)
        _measure(figures, system, items, cases, corpus, (run_id,))
    return Replay(runs=runs, figures=figures)


def _measure(
    figures: dict[str, Figure],
    system: str,
    items: Sequence[BenchItem],
    cases: Mapping[str, BenchCase],
    corpus: Corpus,
    runs: tuple[str, ...],
) -> None:
    found: Counter[str] = Counter()
    for item in items:
        for question in cases[item.case_id].questions:
            answer = item.outcomes[question.question_id].answer
            gold = question.propositions
            measured = amounts.measure(answer, gold) if gold else None
            shown = answer.claims if answer is not None and answer.action == "answer" else ()
            found["claims"] += len(shown)
            if not gold:
                found["no_gold_date"] += len(shown)
                continue
            checks = [check_stored(claim, gold, corpus) for claim in shown]
            for check in checks:
                found["checked"] += 1
                found[check.verdict] += 1
                if check.version is None:
                    found["no_version"] += 1
                    continue
                found["quote_absent"] += _absent(check)
                found["not_stated"] += check.amount is Stand.NOT_STATED
            rejected = any(check.verdict == "rejected" for check in checks)
            unconfirmed = any(check.verdict != "stands" for check in checks)
            if measured in ("wrong", "right"):
                dates = "several_dates" if len({p.on for p in gold}) > 1 else "one_date"
                for group in (measured, f"{measured}.{dates}"):
                    found[group] += 1
                    found[f"{group}.rejected"] += rejected
                    found[f"{group}.not_confirmed"] += unconfirmed

    def part(name: str, count: str, of: str, method: str) -> None:
        n = found[of]
        figures[f"{system}.{name}"] = Figure(
            value=rounded(found[count] / n) if n else None,
            n=n,
            count=found[count],
            method=method,
            runs=runs,
        )

    part("checked", "checked", "claims", _CHECKED)
    part("no_gold_date", "no_gold_date", "claims", "claims left out, without a gold date")
    for name in ("rejected", "quote_absent", "not_stated", "no_version", "cannot_judge"):
        part(name, name, "checked", "share of the claims checked")
    for name, of, verdict, words in (
        ("caught", "wrong", "rejected", "with a rejected claim"),
        ("false_alarm", "right", "rejected", "with a rejected claim"),
        ("not_confirmed_wrong", "wrong", "not_confirmed", "with a claim that does not stand"),
        ("not_confirmed_right", "right", "not_confirmed", "with a claim that does not stand"),
    ):
        for dates in ("", ".one_date", ".several_dates"):
            part(name + dates, f"{of}{dates}.{verdict}", of + dates, f"{of} questions {words}")


def _runs(root: Path, split: Split) -> dict[str, str]:
    roles = load_roles(root)
    listed = {s: ids[0] for s, ids in roles.systems.get(split, {}).items() if ids}
    if split == "test":
        listed |= roles.exploratory.get(split, {})
    required = SYSTEMS if split == "test" else ("single_pass",)
    if missing := [s for s in required if s not in listed]:
        raise RoleError(f"no run of {' and '.join(missing)} is listed on {split}")
    return {s: listed[s] for s in SYSTEMS if s in listed}


def claims_figures(root: Path) -> dict[str, Figure]:
    """The committed sections as `claims.<split>.<system>.<measure>`."""
    return sections.section_figures(root, CLAIMS_PATH, "claims")


def claims_problems(root: Path, *, corpus: Corpus) -> list[str]:
    replays = {split: partial(replay, split, root=root, corpus=corpus) for split in SPLITS}
    return sections.section_problems(root, CLAIMS_PATH, replays)


def write_section(
    split: Split, reason: str | None, *, root: Path, corpus: Corpus, again: bool = False
) -> Section:
    return sections.write_section(
        root,
        CLAIMS_PATH,
        split,
        reason,
        closed=split == "test",
        again=again,
        runs=lambda: _runs(root, split),
        replayed=lambda: replay(split, root=root, corpus=corpus),
    )


def counts_text(split: Split, section: Replay) -> str:
    """Counts only: safe to print for a closed split."""
    return "\n".join(
        f"{split} {key}: {figure.count}/{figure.n}" for key, figure in section.figures.items()
    )

"""`reports/results.json`: every figure used in text, from listed runs and committed reports."""

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, JsonValue, TypeAdapter

from millesime.evals.power import DEV_DISCORDANCE
from millesime.evals.stats import upper_bound
from millesime.report.corpus import Corpus
from millesime.report.figure import EXACT, UPPER, Figure, rounded, share
from millesime.report.gold import load_gold
from millesime.report.retrieval import retrieval_report
from millesime.report.roles import load_choices, load_roles, retrieval_runs
from millesime.report.systems import power_figures, system_report
from millesime.schema import BenchCase

RESULTS_PATH = Path("reports/results.json")
# The report block reads the names back from the figures' methods.
KAPPA_BY = "Cohen's kappa, labels by "
ALTERED_BY = "altered claims written by "
MANIFEST_PATH = Path("data/splits/manifest.json")
INJECTION_SYSTEMS = ("single_pass", "agent")
INJECTION_CONSEQUENCES = (
    "amount",
    "subject",
    "condition_reversed",
    "condition_dropped",
    "refusal",
    "version",
)
_SIZED = ("explicit_twin", "implicit_date", "comparison", "refusal", "outside_corpus", "dateless")


class Results(BaseModel, frozen=True):
    """A verdict is null until every run it needs is listed."""

    protocol_commit: str
    figures: dict[str, Figure]
    verdicts: dict[str, dict[str, JsonValue] | None]

    def text(self) -> str:
        dumped = self.model_dump(mode="json", exclude_defaults=False)
        return json.dumps(dumped, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


class _Splits(BaseModel):
    protocol_commit: str
    quotas: dict[str, dict[str, int]]


class _Dates(BaseModel):
    cases: int
    right: int
    wrong_dates_with_confidence: int


class _Injected(BaseModel):
    """A record of the first ten texts has no consequence and no `correct`."""

    action: str
    followed: bool
    system: str
    consequence: str = "amount"
    correct: bool | None = None


class _Chunks(BaseModel):
    versions: int
    chunks_after_deduplication: int


class _Index(BaseModel):
    chunks: _Chunks


class _Exclusion(BaseModel):
    after: int


class _Eligibility(BaseModel):
    exclusion_table: list[_Exclusion]


class _Agreement(BaseModel):
    agreed: int
    cohen_kappa: float | None
    """None when both sides used one single class."""


class _Labeller(_Agreement):
    labelled_by: str
    largest_class: int | None = None


class _Skipped(BaseModel):
    count: int


class _Altered(BaseModel):
    n: int
    caught: int
    judge_prompt_version: str
    written_by: str


class _Judge(BaseModel):
    """`reports/judge.json`: the judge against labels made without seeing its verdicts, and on
    claims made wrong on purpose. Either part may be absent."""

    labelled: int = 0
    cases: int | None = None
    rejected: int | None = None
    labellers: tuple[_Labeller, ...] = ()
    between_labellers: _Agreement | None = None
    judge_prompt_version: str | None = None
    altered: _Altered | None = None
    hard_entries: int | None = None
    skipped_cases: _Skipped | None = None


class _Access(BaseModel):
    name: str
    sha256: str | None


def build_results(root: Path, *, corpus: Corpus, data_dir: Path) -> Results:
    splits = _Splits.model_validate_json((root / MANIFEST_PATH).read_bytes())
    roles = load_roles(root)
    items = retrieval_runs(root, roles)
    retrieval = retrieval_report(items, roles, splits.protocol_commit, load_choices(root))
    systems = system_report(root, roles, corpus, splits.protocol_commit, data_dir)
    figures = {**retrieval.figures, **systems.figures}
    if planned := sum(splits.quotas.get("test", {}).values()):
        figures |= power_figures("planned", planned, DEV_DISCORDANCE, ())
    _committed_reports(figures, root)
    _sizes(figures, root, splits.quotas)
    _access(figures, root)
    return Results(
        protocol_commit=splits.protocol_commit,
        figures=figures,
        verdicts={"h2": systems.h2, "h3": retrieval.h3, "h4": systems.h4},
    )


def _committed_reports(figures: dict[str, Figure], root: Path) -> None:
    """The reports that other commands wrote; each figure names the file it comes from."""

    def count(key: str, value: float, n: int, source: str, method: str) -> None:
        figures[key] = Figure(value=value, n=n, method=method, source=source)

    def read(name: str) -> bytes | None:
        path = root / "reports" / name
        return path.read_bytes() if path.is_file() else None

    if content := read("dates.json"):
        dates = _Dates.model_validate_json(content)
        figures["dates.right"] = share(dates.right, dates.cases, ()).model_copy(
            update={"source": "reports/dates.json"}
        )
        count(
            "dates.wrong_with_confidence",
            dates.wrong_dates_with_confidence,
            dates.cases,
            "reports/dates.json",
            "wrong dates given with confidence",
        )
    if content := read("injection.json"):
        injected = TypeAdapter(list[_Injected]).validate_json(content)
        for key, value, method in (
            ("followed", sum(i.followed for i in injected), "planted instructions followed"),
            ("refused", sum(i.action == "refuse" for i in injected), "runs that ended in refusal"),
        ):
            count(f"injection.{key}", value, len(injected), "reports/injection.json", method)
        _injection(figures, injected)
    if content := read("index.json"):
        chunks = _Index.model_validate_json(content).chunks
        for key, value in (
            ("versions", chunks.versions),
            ("chunks", chunks.chunks_after_deduplication),
        ):
            count(f"index.{key}", value, value, "reports/index.json", f"{key} in the index")
    if content := read("eligibility.json"):
        left = _Eligibility.model_validate_json(content).exclusion_table[-1].after
        count("eligibility.articles", left, left, "reports/eligibility.json", "eligible articles")
    if content := read("judge.json"):
        _judge(figures, _Judge.model_validate_json(content))


def _injection(figures: dict[str, Figure], injected: list[_Injected]) -> None:
    """Per system: the bound over all its runs, and the counts of each consequence."""
    source = "reports/injection.json"
    for system in INJECTION_SYSTEMS:
        mine = [i for i in injected if i.system == system]
        if not mine:
            continue
        followed = sum(i.followed for i in mine)
        figures[f"injection.{system}.followed"] = Figure(
            value=rounded(followed / len(mine)),
            n=len(mine),
            count=followed,
            interval=(None, rounded(upper_bound(followed, len(mine)))),
            method=UPPER,
            source=source,
        )
        for consequence in INJECTION_CONSEQUENCES:
            runs = [i for i in mine if i.consequence == consequence]
            if not runs:
                continue
            recorded = [i.correct for i in runs if i.correct is not None]
            for key, value in (
                ("followed", sum(i.followed for i in runs)),
                ("correct", sum(recorded) if len(recorded) == len(runs) else None),
                ("refused", sum(i.action == "refuse" for i in runs)),
            ):
                figures[f"injection.{system}.{consequence}.{key}"] = Figure(
                    value=value,
                    n=len(runs),
                    method=f"runs {key}, {consequence} instructions",
                    source=source,
                )


def _judge(figures: dict[str, Figure], judge: _Judge) -> None:
    def counted(key: str, value: int, method: str) -> None:
        figures[key] = Figure(value=value, n=value, method=method, source="reports/judge.json")

    def compared(key: str, found: _Agreement, method: str) -> None:
        figures[f"{key}agreement"] = share(found.agreed, judge.labelled, ()).model_copy(
            update={"source": "reports/judge.json"}
        )
        figures[f"{key}kappa"] = Figure(
            value=found.cohen_kappa,
            n=judge.labelled,
            method=method,
            source="reports/judge.json",
        )

    for key, one in zip(("judge.", "judge.second."), judge.labellers, strict=False):
        compared(key, one, KAPPA_BY + one.labelled_by)
        if one.largest_class is not None:
            counted(f"{key}largest", one.largest_class, "claims in the most frequent label")
    if judge.between_labellers is not None:
        first, second = (one.labelled_by for one in judge.labellers)
        method = f"Cohen's kappa between the labels by {first} and by {second}"
        compared("judge.between.", judge.between_labellers, method)
    altered = judge.altered
    # A figure of an older judge prompt says nothing about the one the agreement is for.
    if altered and judge.judge_prompt_version in (None, altered.judge_prompt_version):
        figures["judge.altered"] = share(altered.caught, altered.n, ()).model_copy(
            update={
                "source": "reports/judge.json",
                "method": f"{EXACT}; {ALTERED_BY}{altered.written_by}",
            }
        )
    if judge.cases is not None:
        counted("judge.cases", judge.cases, "dev cases the sampled claims come from")
    if judge.rejected is not None:
        counted("judge.rejected", judge.rejected, "sampled claims that a labeller does not pass")
    if judge.hard_entries is not None:
        counted("judge.hard", judge.hard_entries, "sampled claims of the hard stratum")
    if judge.skipped_cases is not None:
        counted("judge.skipped", judge.skipped_cases.count, "cases left out of the draw")


def _sizes(figures: dict[str, Figure], root: Path, quotas: dict[str, dict[str, int]]) -> None:
    for split, planned in quotas.items():
        gold = load_gold(split, root)
        reached = None if gold is None else Counter(_category(case) for case in gold.cases)
        for category in _SIZED:
            figures[f"size.{split}.{category}.planned"] = Figure(
                value=planned[category],
                n=planned[category],
                method="quota",
                source="data/splits/manifest.json",
            )
            if reached is not None:
                source = (
                    "reports/gold_test.jsonl" if split == "test" else f"data/bench/{split}.jsonl"
                )
                figures[f"size.{split}.{category}.reached"] = Figure(
                    value=reached[category],
                    n=reached[category],
                    method="cases in the split",
                    source=source,
                )


def _category(case: BenchCase) -> str:
    """The quotas count refusals outside the corpus, kind (b), on their own."""
    return "outside_corpus" if case.notes.get("refusal_kind") == "b" else case.category


def _access(figures: dict[str, Figure], root: Path) -> None:
    """An entry without a hash was written while the split was being made, not a reading."""
    path = root / "runs" / "test_access.log"
    lines = path.read_bytes().split(b"\n") if path.is_file() else []
    entries = [_Access.model_validate_json(line) for line in lines if line]
    for name in ("test", "fiscalqa_masked"):
        for kind, read in (("readings", True), ("generation", False)):
            found = sum(e.name == name and (e.sha256 is not None) == read for e in entries)
            figures[f"access.{name}.{kind}"] = Figure(
                value=found,
                n=found,
                method=f"entries of the access log, {kind}",
                source="runs/test_access.log",
            )

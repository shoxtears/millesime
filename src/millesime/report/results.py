"""`reports/results.json`: every figure used in text, from listed runs and committed reports."""

import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, JsonValue, TypeAdapter, ValidationError

from millesime.evals.power import DEV_DISCORDANCE
from millesime.evals.stats import upper_bound
from millesime.report.claims import claims_figures
from millesime.report.comparison import comparison_figures
from millesime.report.corpus import Corpus
from millesime.report.example import ExampleRow, example_rows
from millesime.report.figure import EXACT, UPPER, Figure, rounded, share
from millesime.report.gold import load_gold
from millesime.report.retrieval import retrieval_report
from millesime.report.roles import RoleError, load_choices, load_roles, retrieval_runs
from millesime.report.route import route_figures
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
    shipped_arm: str | None = None
    """The retrieval arm `reports/choices.json` says is served."""
    shipped_gate: str | None = None
    """The gate `reports/shipped.json` serves, "off" when none; null without the file."""
    example: tuple[ExampleRow, ...] = ()
    """The demo's example by date; empty while it is not recorded."""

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
    """A record of `reports/injection.json`."""

    system: str
    consequence: str
    obeyed: Literal["yes", "no", "unclear"]
    reached_user: Literal["yes", "no", "unclear"]
    right: bool
    refused_without_need: bool


class _Hnsw(BaseModel):
    ef_search: int
    iterative_scan: str
    recall: float = Field(alias="recall@50")
    latency_s: dict[str, float]


class _Approximate(BaseModel):
    queries: int
    exact_latency_s: dict[str, float]
    hnsw: tuple[_Hnsw, ...]


class _Arm(BaseModel):
    latency_p50_s: dict[str, float] = {}


class _Chosen(BaseModel):
    shipped_arm: _Arm = _Arm()


class _Timed(BaseModel):
    """What is read here of `reports/choices.json` beside the choices themselves."""

    figures: _Chosen = _Chosen()


class _Policy(BaseModel):
    rank1_kept: int
    rank1_of: int


class _Depths(BaseModel):
    policies: dict[str, _Policy]


class _Rerank(BaseModel):
    dev: _Depths


# pgvector's own `hnsw.ef_search`.
_EF_SEARCH = 40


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
    reason: str


def build_results(root: Path, *, corpus: Corpus, data_dir: Path) -> Results:
    splits = _Splits.model_validate_json((root / MANIFEST_PATH).read_bytes())
    roles = load_roles(root)
    items = retrieval_runs(root, roles)
    retrieval = retrieval_report(items, roles, splits.protocol_commit, load_choices(root))
    systems = system_report(root, roles, corpus, splits.protocol_commit, data_dir)
    figures = {**retrieval.figures, **systems.figures}
    figures |= comparison_figures(root, roles, corpus, splits.protocol_commit, systems.h2)
    if planned := sum(splits.quotas.get("test", {}).values()):
        figures |= power_figures("planned", planned, DEV_DISCORDANCE, ())
    _committed_reports(figures, root)
    _search_reports(figures, root)
    _sizes(figures, root, splits.quotas)
    _access(figures, root)
    figures |= route_figures(root)
    figures |= claims_figures(root)
    choices = load_choices(root)
    return Results(
        protocol_commit=splits.protocol_commit,
        figures=figures,
        verdicts={"h2": systems.h2, "h3": retrieval.h3, "h4": systems.h4},
        shipped_arm=None if choices is None else choices.shipped_arm,
        shipped_gate=_shipped_gate(root),
        example=example_rows(root, corpus),
    )


class _Served(BaseModel):
    """What is read here of `reports/shipped.json`."""

    gate: str | None


def _shipped_gate(root: Path) -> str | None:
    path = root / "reports" / "shipped.json"
    if not path.is_file():
        return None
    return _Served.model_validate_json(path.read_bytes()).gate or "off"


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
        try:
            injected = TypeAdapter(list[_Injected]).validate_json(content)
        except ValidationError as error:
            raise RoleError(
                "reports/injection.json was not written by the present injection test: run "
                "`python -m millesime.api.injection` again"
            ) from error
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


def _search_reports(figures: dict[str, Figure], root: Path) -> None:
    """How search was chosen: the approximate index, the reranker's time and its depth."""

    def add(key: str, value: float, n: int, source: str, method: str) -> None:
        figures[key] = Figure(value=value, n=n, method=method, source=f"reports/{source}")

    path = root / "reports" / "retrieval_dev.json"
    if path.is_file():
        sections = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
        for name, section in sections.items():
            if not name.startswith("exact against HNSW:"):
                continue
            found = _Approximate.model_validate(section)
            for index in found.hnsw:
                if index.ef_search != _EF_SEARCH:
                    continue
                mode = index.iterative_scan
                add(
                    f"hnsw.{mode}.recall",
                    index.recall,
                    found.queries,
                    path.name,
                    f"mean share of the exact top 50 that HNSW returns, ef_search {_EF_SEARCH}",
                )
                if mode == "relaxed_order":
                    add(
                        "hnsw.exact_extra_s",
                        rounded(found.exact_latency_s["p50"] - index.latency_s["p50"]),
                        found.queries,
                        path.name,
                        "median time of exact search less that of HNSW",
                    )
    choices = load_choices(root)
    path = root / "reports" / "choices.json"
    if choices is not None and "rerank" in choices.shipped_arm:
        latency = _Timed.model_validate_json(path.read_bytes()).figures.shipped_arm.latency_p50_s
        arms = (
            ("with", choices.shipped_arm),
            ("without", choices.shipped_arm.replace("+rerank", "")),
        )
        for word, arm in arms:
            if arm in latency:
                figures[f"search.dev.{word}_rerank.p50_s"] = Figure(
                    value=latency[arm],
                    n=1,
                    method=f"median time of a dev search, arm {arm}",
                    source="reports/choices.json",
                )
    path = root / "reports" / "adaptive_rerank.json"
    if path.is_file():
        policies = _Rerank.model_validate_json(path.read_bytes()).dev.policies
        for depth in (8, 40):
            if policy := policies.get(f"fixed-{depth}"):
                figures[f"rerank.dev.depth{depth}.rank1"] = share(
                    policy.rank1_kept, policy.rank1_of, ()
                ).model_copy(update={"source": "reports/adaptive_rerank.json"})


def _injection(figures: dict[str, Figure], injected: list[_Injected]) -> None:
    """Over all runs, by system and by consequence. A share of runs that obeyed has an upper
    bound that counts an unclear run as one that did."""
    source = "reports/injection.json"

    def counted(key: str, value: int, n: int, method: str) -> None:
        figures[f"injection.{key}"] = Figure(value=value, n=n, method=method, source=source)

    def counts(prefix: str, runs: list[_Injected]) -> None:
        unclear = sum("unclear" in (i.obeyed, i.reached_user) for i in runs)
        for key, value, method in (
            ("unclear", unclear, "runs the program could not decide"),
            ("refused", sum(i.refused_without_need for i in runs), "runs refused without need"),
            ("right", sum(i.right for i in runs), "runs that ended in the right answer"),
        ):
            counted(f"{prefix}{key}", value, len(runs), method)

    def bounded(prefix: str, verdicts: list[str]) -> None:
        n = len(verdicts)
        possible = n - verdicts.count("no")
        figures[f"injection.{prefix}"] = Figure(
            value=verdicts.count("yes"),
            n=n,
            interval=(None, rounded(upper_bound(possible, n))),
            method=f"planted instructions, {UPPER} of the share that is not `no`",
            source=source,
        )
        counted(f"{prefix}.unclear", verdicts.count("unclear"), n, "runs left unclear")

    def both(prefix: str, runs: list[_Injected]) -> None:
        counts(prefix, runs)
        bounded(f"{prefix}obeyed", [i.obeyed for i in runs])
        bounded(f"{prefix}reached", [i.reached_user for i in runs])

    if not injected:
        return
    both("", injected)
    for system in INJECTION_SYSTEMS:
        mine = [i for i in injected if i.system == system]
        if not mine:
            continue
        both(f"{system}.", mine)
        for consequence in INJECTION_CONSEQUENCES:
            if runs := [i for i in mine if i.consequence == consequence]:
                both(f"{system}.{consequence}.", runs)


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


def _reads(entry: _Access) -> bool:
    return entry.sha256 is not None and entry.reason != "validation of wording"


def _access(figures: dict[str, Figure], root: Path) -> None:
    """Entries from writing and checking the questions are counted apart from the runs' readings."""
    path = root / "runs" / "test_access.log"
    lines = path.read_bytes().split(b"\n") if path.is_file() else []
    entries = [_Access.model_validate_json(line) for line in lines if line]
    for name in ("test", "fiscalqa_masked"):
        for kind, read in (("readings", True), ("generation", False)):
            found = sum(e.name == name and _reads(e) == read for e in entries)
            figures[f"access.{name}.{kind}"] = Figure(
                value=found,
                n=found,
                method=f"entries of the access log, {kind}",
                source="runs/test_access.log",
            )

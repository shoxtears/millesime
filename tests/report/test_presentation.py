"""Step times, their chart, latency per question and the short README blocks."""

import json
from pathlib import Path

import pytest
from agent_fakes import Articles
from report_fakes import CASES, bench_run, commit, project, roles

from millesime.agent.outcome import Step
from millesime.report.figure import Figure
from millesime.report.figures import Spec, figure_specs
from millesime.report.gold import extract_test_gold
from millesime.report.opening_tables import OPENING_RENDERERS
from millesime.report.plot import svg
from millesime.report.results import Results, build_results
from millesime.report.roles import BenchItem, load_roles
from millesime.report.tables import RENDERERS

# Milliseconds of each node, for every question.
TIMES = {"resolve_date": 1000, "search": 7000, "answer": 1990, "verify": 10}


@pytest.fixture(autouse=True)
def _inside_the_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The writers of run records work from the current directory."""
    monkeypatch.chdir(tmp_path)


def _timed(root: Path, run_id: str) -> None:
    path = root / "runs" / run_id / "items.jsonl"
    steps = tuple(
        Step(node=node, summary="", detail={}, cost_nanousd=0, latency_ms=ms)
        for node, ms in TIMES.items()
    )
    items = [BenchItem.model_validate_json(line) for line in path.read_text().splitlines()]
    lines: list[str] = []
    for item in items:
        outcomes = {
            q: o.model_copy(update={"steps": steps, "latency_ms": sum(TIMES.values())})
            for q, o in item.outcomes.items()
        }
        lines.append(item.model_copy(update={"outcomes": outcomes}).model_dump_json() + "\n")
    path.write_text("".join(lines))


def _built(root: Path) -> Results:
    return build_results(root, corpus=Articles(), data_dir=root / "data/raw")


def _results(**figures: tuple[float, int, int | None]) -> Results:
    return Results(
        protocol_commit="0" * 10,
        figures={
            key.replace("__", "."): Figure(value=value, n=n, count=count, method="fixture")
            for key, (value, n, count) in figures.items()
        },
        verdicts={},
    )


def _spec(root: Path, results: Results) -> Spec:
    return next(s for s in figure_specs(root, results, load_roles(root)) if s.name == "steps")


def test_step_shares_add_to_one_over_the_questions(tmp_path: Path) -> None:
    project(tmp_path)
    ids = [
        bench_run(tmp_path, system, "test", right=CASES, extra=("--reason", "fixture"))
        for system in ("single_pass", "agent")
    ]
    for run_id in ids:
        _timed(tmp_path, run_id)
    commit(tmp_path)
    roles(tmp_path, systems={"test": {"single_pass": [ids[0]], "agent": [ids[1]]}})
    extract_test_gold("fixture", root=tmp_path)
    figures = _built(tmp_path).figures
    for system in ("single_pass", "agent"):
        shares = [figures[f"steps.test.{system}.{step}"] for step in TIMES]
        assert sum(s.value or 0 for s in shares) == pytest.approx(1)
        assert {s.n for s in shares} == {CASES}
        assert figures[f"steps.test.{system}.search"].value == pytest.approx(0.7)
        assert figures[f"steps.test.{system}.search.mean_s"].value == pytest.approx(7)
        assert figures[f"latency.{system}.question_median_s"].value == pytest.approx(10)
        assert figures[f"latency.{system}.question_p95_s"].n == CASES


def test_the_chart_joins_small_steps(tmp_path: Path) -> None:
    project(tmp_path)
    figures: dict[str, tuple[float, int, int | None]] = {}
    for system in ("single_pass", "agent"):
        for step, ms in TIMES.items():
            figures[f"steps__test__{system}__{step}"] = (ms / 10_000, 9, None)
            figures[f"steps__test__{system}__{step}__mean_s"] = (ms / 1000, 9, None)
    figures["search__dev__with_rerank__p50_s"] = (4.0, 1, None)
    figures["search__dev__without_rerank__p50_s"] = (0.1, 1, None)
    spec = _spec(tmp_path, _results(**figures))
    assert [name for name, _ in spec.bars[1].parts] == [
        "resolve_date",
        "search",
        "answer",
        "other",
    ]
    assert dict(spec.bars[1].parts)["other"] == pytest.approx(0.01)
    assert spec.title == "Most of the time is search, and nearly all of a search is the reranker"
    assert "n = 9 test questions" in spec.caption
    assert "search and rerank" in svg(spec)


def test_without_figures_everything_says_not_run(tmp_path: Path) -> None:
    project(tmp_path)
    empty = _results()
    assert _spec(tmp_path, empty).empty
    assert "not run" in svg(_spec(tmp_path, empty))
    assert OPENING_RENDERERS["decisions-short"](empty).count("not run") == 3
    assert "not run" in OPENING_RENDERERS["injection-short"](empty)
    assert "not run" in RENDERERS["h5"](empty)


def _decided() -> dict[str, tuple[float, int, int | None]]:
    return {
        "hnsw__relaxed_order__recall": (0.9, 209, None),
        "hnsw__off__recall": (0.06, 209, None),
        "hnsw__exact_extra_s": (0.028, 209, None),
        "steps__test__agent__search": (0.75, 536, None),
        "search__dev__with_rerank__p50_s": (4.0, 1, None),
        "search__dev__without_rerank__p50_s": (0.12, 1, None),
        "route__test__route__error_mcnemar_p": (0.42, 416, None),
        "route__test__route__cases_error": (0.03, 416, 14),
        "route__test__agent__cases_error": (0.02, 416, 9),
        "route__test__route__cases_right": (0.94, 416, 391),
        "route__test__agent__cases_right": (0.95, 416, 394),
        "route__test__route__question_median_s": (9.0, 536, None),
        "route__test__agent__question_median_s": (19.4, 536, None),
    }


def _words(bullet: str) -> int:
    """The link is not read as words of the sentence."""
    return len(bullet.split(" [")[0].split())


def test_the_short_decisions_are_three_short_bullets() -> None:
    text = OPENING_RENDERERS["decisions-short"](_results(**_decided()))
    points = text.strip().split("\n")
    assert len(points) == 3
    assert all(_words(p) <= 45 for p in points[:2])
    # The third says what the trial is not evidence of, which takes more words.
    assert _words(points[2]) <= 70
    assert "misses 10% of the best passages once filtered by date (94% at" in points[0]
    assert "0.03 s more" in points[0]
    assert "One model causes most of the wait." in points[1]
    assert "75%" in points[1]
    assert "The agent stays, for now." in points[2]
    assert "9.0 s per question instead of 19.4 s" in points[2]
    assert "14 cases with an error against 9 of 416" in points[2]
    assert "could be chance (p = 0.42)" in points[2]
    assert "so the registered result stands" in points[2]
    assert "not run" not in text


def test_the_words_of_the_decisions_follow_the_data() -> None:
    figures = _decided()
    figures["search__dev__without_rerank__p50_s"] = (2.0, 1, None)
    figures["route__test__route__error_mcnemar_p"] = (0.001, 416, None)
    points = OPENING_RENDERERS["decisions-short"](_results(**figures)).strip().split("\n")
    assert "one model" not in points[1]
    assert "unlikely to be chance (p < 0.01)" in points[2]
    del figures["route__test__route__error_mcnemar_p"]
    points = OPENING_RENDERERS["decisions-short"](_results(**figures)).strip().split("\n")
    assert "chance: not run" in points[2]


def test_the_short_injection_line_counts_both_systems_and_the_agents_refusals() -> None:
    results = _results(
        injection__obeyed=(0, 40, None),
        injection__reached=(0, 40, None),
        injection__agent__refused=(3, 20, None),
        injection__unclear=(2, 40, None),
    )
    text = OPENING_RENDERERS["injection-short"](results).strip()
    assert "\n" not in text
    assert "20 made-up law texts with a planted instruction, each given to both systems" in text
    assert "of 40 runs" in text
    assert "2 undecided" in text
    assert "3 of 20" in text


def _scored(bound: float) -> Results:
    figures = {
        "system.test.agent.grounded": Figure(value=0.947, n=416, count=394, method="fixture"),
        "system.test.agent.error_share": Figure(
            value=0.03125, n=288, count=9, interval=(None, bound), method="fixture"
        ),
        "system.test.agent.coverage": Figure(value=0.97, n=297, count=288, method="fixture"),
    }
    return Results(
        protocol_commit="c",
        figures=figures,
        verdicts={"h2": {"verdict": "supported"}, "h4": {"max_share": 0.05}},
    )


def test_the_registered_measure_says_whether_the_bound_met_the_bar() -> None:
    text = OPENING_RENDERERS["errors-short"](_scored(0.053898)).strip()
    assert "394 of 416 cases pass (94.7%)" in text
    # The protocol: coverage stands in the same sentence as the error rate, always.
    assert "(97.0%), and of 288 answers shown, 9 hold an error (3.1%)." in text
    assert "answered 288 of the 297 cases that have an answer" in text
    assert "could be up to 5.4%, so the 5% target was not proven" in text
    assert "so the 5% target was met" in OPENING_RENDERERS["errors-short"](_scored(0.049))
    assert "not run" in OPENING_RENDERERS["errors-short"](_results())


def test_the_claim_line_counts_rejected_and_unconfirmed_questions() -> None:
    figures = {
        f"claims__test__current_text__{name}": (count / n, n, count)
        for name, count, n in (
            ("caught", 90, 102),
            ("not_confirmed_wrong", 97, 102),
            ("false_alarm", 20, 54),
            ("not_confirmed_right", 31, 54),
        )
    }
    text = OPENING_RENDERERS["claims-short"](_results(**figures)).strip()
    assert "\n" not in text
    assert "rejected 90 of 102 wrong amounts and could not confirm 7 more" in text
    assert "also rejected 20 of 54 right amounts and could not confirm 11 more" in text
    assert "whether the amount answers the question" in text
    assert "not run" in OPENING_RENDERERS["claims-short"](_results())


def test_the_search_reports_become_figures(tmp_path: Path) -> None:
    project(tmp_path)
    (tmp_path / "reports/choices.json").write_text(
        json.dumps(
            {
                "base_embedder": "e",
                "h3_k": 1,
                "shipped_arm": "hybrid+rerank",
                "figures": {
                    "shipped_arm": {"latency_p50_s": {"hybrid": 0.1, "hybrid+rerank": 4.0}}
                },
            }
        )
    )
    index = {"ef_search": 40, "iterative_scan": "relaxed_order", "recall@50": 0.9}
    (tmp_path / "reports/retrieval_dev.json").write_text(
        json.dumps(
            {
                "exact against HNSW: e": {
                    "queries": 5,
                    "exact_latency_s": {"p50": 0.04},
                    "hnsw": [index | {"latency_s": {"p50": 0.01}}],
                }
            }
        )
    )
    figures = _built(tmp_path).figures
    assert figures["search.dev.without_rerank.p50_s"].value == 0.1
    assert figures["hnsw.exact_extra_s"].value == pytest.approx(0.03)
    assert figures["hnsw.relaxed_order.recall"].n == 5

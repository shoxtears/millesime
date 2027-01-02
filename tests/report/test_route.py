"""The route replayed from stored runs, on the fake repository of the report tests."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from agent_fakes import Articles
from report_fakes import CASES, bench_run, case_id, commit, project, roles

from millesime.agent.outcome import Step
from millesime.evals.cases import Reason, ReasonCode
from millesime.report import route
from millesime.report.gold import extract_test_gold
from millesime.report.results import Results
from millesime.report.roles import BenchItem, RoleError
from millesime.report.sections import Earlier, load_sections
from millesime.report.tables import RENDERERS
from millesime.schema import Answer, BenchCase

STORE = Articles()
Edit = Callable[[BenchItem], BenchItem]


@pytest.fixture(autouse=True)
def _inside_the_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The writers of run records work from the current directory."""
    monkeypatch.chdir(tmp_path)


def _runs(root: Path, split: str = "dev", *, single: int = CASES, agent: int = CASES) -> list[str]:
    """Each system is right on that many cases, and wrong but passing the check on the rest."""
    project(root)
    extra = ("--reason", "fixture") if split == "test" else ()
    ids = [
        bench_run(root, system, split, right=right, extra=extra)
        for system, right in (("single_pass", single), ("agent", agent))
    ]
    commit(root)
    roles(root, systems={split: {"single_pass": [ids[0]], "agent": [ids[1]]}})
    if split == "test":
        extract_test_gold("fixture", root=root)
    return ids


def _edit(root: Path, run_id: str, number: int, change: Edit, split: str = "dev") -> None:
    path = root / "runs" / run_id / "items.jsonl"
    items = [BenchItem.model_validate_json(line) for line in path.read_text().splitlines()]
    wanted = case_id(split, number)
    items = [change(i) if i.case_id == wanted else i for i in items]
    path.write_text("".join(i.model_dump_json() + "\n" for i in items))


def _outcome(**changes: object) -> Edit:
    def change(item: BenchItem) -> BenchItem:
        outcomes = {q: o.model_copy(update=changes) for q, o in item.outcomes.items()}
        return item.model_copy(update={"outcomes": outcomes})

    return change


def _bad_quote(item: BenchItem) -> BenchItem:
    answer = next(iter(item.outcomes.values())).answer
    assert answer is not None
    claims = tuple(
        c.model_copy(update={"quote": "nulle part dans le texte"}) for c in answer.claims
    )
    return _outcome(answer=answer.model_copy(update={"claims": claims}))(item)


def _count(found: route.Replay, key: str) -> int | None:
    return found.figures[key].count


def _replay(root: Path, split: route.Split = "dev") -> route.Replay:
    return route.replay(split, root=root, corpus=STORE)


def test_escalates_for_each_reason_and_keeps_a_question_back(tmp_path: Path) -> None:
    single, _ = _runs(tmp_path)
    refusal = Answer(action="refuse", claims=(), reason="non")
    ask = Answer(action="ask", claims=(), reason="quelle date ?")
    _edit(tmp_path, single, 0, _outcome(answer=refusal))
    _edit(tmp_path, single, 1, _outcome(answer=None))
    _edit(tmp_path, single, 2, _bad_quote)
    _edit(tmp_path, single, 3, _outcome(answer=ask))

    found = _replay(tmp_path)

    assert _count(found, "route.escalated") == 3
    for why in route.WHY:
        assert _count(found, f"route.escalated.{why}") == 1
    # The three escalated questions take the agent's right answer; the ask stays.
    assert _count(found, "route.right") == CASES - 1
    assert _count(found, "route.none") == 1


def test_the_date_is_read_once_in_an_escalated_question(tmp_path: Path) -> None:
    single, agent = _runs(tmp_path, single=CASES)

    def step(node: str, ms: int) -> Step:
        return Step(node=node, summary="", detail={}, cost_nanousd=ms * 10, latency_ms=ms)

    for number in range(CASES):
        _edit(
            tmp_path,
            single,
            number,
            _outcome(answer=None, latency_ms=3000, cost_nanousd=30000),
        )
        _edit(
            tmp_path,
            agent,
            number,
            _outcome(
                steps=(step("resolve_date", 1000), step("answer", 4000)),
                latency_ms=5000,
                cost_nanousd=50000,
            ),
        )

    figures = _replay(tmp_path).figures

    assert figures["route.question_median_s"].value == 7.0
    assert figures["route.question_median_usd"].value == 70000 / 1e9
    assert figures["route.total_usd"].value == CASES * 70000 / 1e9
    assert figures["single_pass.question_median_s"].value == 3.0


def test_a_case_of_two_questions_takes_each_from_the_arm_that_answered(tmp_path: Path) -> None:
    single, agent = _runs(tmp_path)
    gold_path = tmp_path / "data/bench/dev.jsonl"
    cases = [BenchCase.model_validate_json(line) for line in gold_path.read_text().splitlines()]
    first = cases[0].questions[0]
    second = first.model_copy(update={"question_id": "second"})
    cases[0] = cases[0].model_copy(
        update={"category": "explicit_twin", "questions": (first, second)}
    )
    gold_path.write_text("".join(c.model_dump_json() + "\n" for c in cases))
    sha = hashlib.sha256(gold_path.read_bytes()).hexdigest()

    def doubled(item: BenchItem) -> BenchItem:
        outcome = item.outcomes[first.question_id]
        score = item.score.questions[0].model_copy(update={"question_id": "second"})
        both = (*item.score.questions, score)
        return item.model_copy(
            update={
                "category": "explicit_twin",
                "outcomes": {**item.outcomes, "second": outcome},
                "score": item.score.model_copy(
                    update={"category": "explicit_twin", "questions": both}
                ),
            }
        )

    for run_id in (single, agent):
        manifest = tmp_path / "runs" / run_id / "manifest.json"
        content = json.loads(manifest.read_bytes())
        content["dataset_sha256"]["dev.jsonl"] = sha
        manifest.write_text(json.dumps(content))
        _edit(tmp_path, run_id, 0, doubled)

    def second_unanswered(item: BenchItem) -> BenchItem:
        outcome = item.outcomes["second"].model_copy(update={"answer": None, "latency_ms": 1000})
        return item.model_copy(update={"outcomes": {**item.outcomes, "second": outcome}})

    _edit(tmp_path, single, 0, second_unanswered)

    found = _replay(tmp_path)

    assert _count(found, "route.escalated") == 1
    assert found.figures["route.escalated"].n == CASES + 1
    assert _count(found, "route.right") == CASES + 1
    assert found.figures["route.cases_right"].n == CASES


def test_a_wrong_answer_that_passes_the_check_stays_an_error(tmp_path: Path) -> None:
    _runs(tmp_path, single=CASES - 2, agent=CASES)

    found = _replay(tmp_path)

    assert _count(found, "route.escalated") == 0
    assert _count(found, "route.cases_error") == 2
    assert _count(found, "route.wrong") == 2
    assert _count(found, "agent.cases_error") == 0
    assert _count(found, "route.only_agent_right") == 2
    assert _count(found, "route.only_route_right") == 0


def _log(root: Path) -> list[dict[str, str]]:
    return [json.loads(x) for x in (root / "runs/test_access.log").read_text().splitlines()]


def test_the_test_split_is_replayed_once_and_logged_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _runs(tmp_path, "test")
    before = len(_log(tmp_path))
    with pytest.raises(RoleError, match="--reason"):
        route.write_section("test", "  ", root=tmp_path, corpus=STORE)
    assert len(_log(tmp_path)) == before

    seen: list[int] = []
    real = route.replay

    def watched(split: route.Split, **kwargs: object) -> route.Replay:
        seen.append(len(_log(tmp_path)))
        return real(split, root=tmp_path, corpus=STORE)

    monkeypatch.setattr(route, "replay", watched)
    section = route.write_section("test", "one look", root=tmp_path, corpus=STORE)

    assert seen == [before + 1]
    assert _log(tmp_path)[-1]["reason"] == "one look"
    assert _log(tmp_path)[-1]["sha256"]
    assert section.runs.keys() == {"single_pass", "agent"}
    with pytest.raises(RoleError, match="--again"):
        route.write_section("test", "again", root=tmp_path, corpus=STORE)
    with pytest.raises(RoleError, match="--reason"):
        route.write_section("test", None, root=tmp_path, corpus=STORE, again=True)
    assert len(_log(tmp_path)) == before + 1

    second = route.write_section("test", "two", root=tmp_path, corpus=STORE, again=True)
    third = route.write_section("test", "three", root=tmp_path, corpus=STORE, again=True)

    assert [e["reason"] for e in _log(tmp_path)[before:]] == ["one look", "two", "three"]
    assert second.earlier == (Earlier(commit=section.commit, reason="one look"),)
    assert [e.reason for e in third.earlier] == ["one look", "two"]
    assert load_sections(tmp_path, route.ROUTE_PATH)["test"] == third

    monkeypatch.setattr(route, "replay", real)
    assert route.route_problems(tmp_path, corpus=STORE) == []
    assert len(_log(tmp_path)) == before + 3


def test_the_errors_are_counted_by_who_makes_them_and_by_kind(tmp_path: Path) -> None:
    single, agent = _runs(tmp_path)

    def failed(*codes: ReasonCode) -> Edit:
        def change(item: BenchItem) -> BenchItem:
            reasons = tuple(Reason(code=code) for code in codes)
            questions = tuple(
                q.model_copy(update={"error": True, "grounded": False, "reasons": reasons})
                for q in item.score.questions
            )
            return item.model_copy(
                update={"score": item.score.model_copy(update={"questions": questions})}
            )

        return change

    # Case 0 fails on the route only, in two kinds; case 1 on both; cases 2 and 3 on the agent.
    _edit(tmp_path, single, 0, failed(ReasonCode.WRONG_UNIT, ReasonCode.UNSUPPORTED))
    _edit(tmp_path, single, 1, failed(ReasonCode.CONDITION_CONTRADICTS))
    # An answer where none was due carries no kind of its own.
    _edit(tmp_path, single, 4, failed(ReasonCode.WRONG_ACTION))
    for number in (1, 2, 3):
        _edit(tmp_path, agent, number, failed(ReasonCode.WRONG_VERSION))

    found = _replay(tmp_path)

    assert _count(found, "route.only_route_error") == 2
    assert _count(found, "route.only_agent_error") == 2
    assert _count(found, "route.both_error") == 1
    assert found.figures["route.error_mcnemar_p"].value == 1.0
    assert found.figures["route.error_mcnemar_p"].n == CASES
    for kind, route_count, agent_count, only in (
        ("condition", 1, 0, 0),
        ("amount", 1, 0, 1),
        ("source", 0, 3, 0),
        ("unsupported", 1, 0, 1),
        ("other", 1, 0, 1),
    ):
        assert _count(found, f"route.error_kind.{kind}") == route_count
        assert _count(found, f"agent.error_kind.{kind}") == agent_count
        assert _count(found, f"route.only_route_error.kind.{kind}") == only


def test_check_notices_a_changed_section_and_the_block_reads_it(tmp_path: Path) -> None:
    _runs(tmp_path, single=CASES - 1)
    route.write_section("dev", None, root=tmp_path, corpus=STORE)
    assert route.route_problems(tmp_path, corpus=STORE) == []
    figures = route.route_figures(tmp_path)
    assert figures["route.dev.route.cases_error"].count == 1

    text = RENDERERS["route"](Results(protocol_commit="c", figures=figures, verdicts={}))
    assert "| Route |" in text
    assert "0 of 6 questions went on to the agent" in text
    assert "Exploratory" not in text

    path = tmp_path / route.ROUTE_PATH
    content = json.loads(path.read_bytes())
    content["dev"]["figures"]["route.cases_error"]["count"] = 0
    path.write_text(json.dumps(content))
    assert "dev section differs" in route.route_problems(tmp_path, corpus=STORE)[0]


def test_without_the_file_there_is_nothing(tmp_path: Path) -> None:
    assert route.route_figures(tmp_path) == {}
    assert route.route_problems(tmp_path, corpus=STORE) == []
    text = RENDERERS["route"](Results(protocol_commit="c", figures={}, verdicts={}))
    assert "not run" in text

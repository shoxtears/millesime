"""The claim check over stored answers, on the fake repository of the report tests."""

import json
from datetime import date
from pathlib import Path

import pytest
from agent_fakes import Articles
from report_fakes import CASES, bench_run, case_id, commit, project, roles

from millesime.report import claims
from millesime.report.figure import Figure
from millesime.report.gold import extract_test_gold, load_gold
from millesime.report.results import Results
from millesime.report.roles import BenchItem, RoleError, read_items
from millesime.report.sections import Replay
from millesime.report.tables import RENDERERS
from millesime.schema import Claim

STORE = Articles()


@pytest.fixture(autouse=True)
def _inside_the_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The writers of run records work from the current directory."""
    monkeypatch.chdir(tmp_path)


def _runs(root: Path, split: str = "dev", right: int = CASES - 2) -> str:
    """Right on that many cases; on the rest the claim cites article 901 and states 40 €."""
    project(root)
    extra = ("--reason", "fixture") if split == "test" else ()
    run_id = bench_run(root, "single_pass", split, right=right, extra=extra)
    commit(root)
    roles(root, systems={split: {"single_pass": [run_id]}})
    if split == "test":
        extract_test_gold("fixture", root=root)
    return run_id


def _count(found: Replay, measure: str) -> tuple[int | None, int]:
    figure = found.figures[f"single_pass.{measure}"]
    return figure.count, figure.n


def _edit(root: Path, run_id: str, number: int, **changes: str) -> None:
    """Change every claim of one case."""
    path = root / "runs" / run_id / "items.jsonl"
    items = [BenchItem.model_validate_json(line) for line in path.read_text().splitlines()]

    def broken(item: BenchItem) -> BenchItem:
        outcomes = {}
        for key, outcome in item.outcomes.items():
            answer = outcome.answer
            assert answer is not None
            stated = tuple(c.model_copy(update=changes) for c in answer.claims)
            answer = answer.model_copy(update={"claims": stated})
            outcomes[key] = outcome.model_copy(update={"answer": answer})
        return item.model_copy(update={"outcomes": outcomes})

    wanted = case_id("dev", number)
    items = [broken(i) if i.case_id == wanted else i for i in items]
    path.write_text("".join(i.model_dump_json() + "\n" for i in items))


def test_counts_what_is_rejected_caught_and_falsely_alarmed(tmp_path: Path) -> None:
    run_id = _runs(tmp_path)
    # A right amount with a quote that is not there: a false alarm.
    _edit(tmp_path, run_id, 0, quote="nulle part")
    # One wrong answer states an amount its article does not: caught. The other quotes another
    # article and its amount faithfully, which the check cannot judge.
    _edit(tmp_path, run_id, CASES - 1, value="41")

    found = claims.replay("dev", root=tmp_path, corpus=STORE)

    assert found.runs == {"single_pass": run_id}
    assert _count(found, "checked") == (CASES, CASES)
    assert _count(found, "rejected") == (2, CASES)
    assert _count(found, "caught") == (1, 2)
    assert _count(found, "false_alarm") == (1, CASES - 2)
    # The faithful quote of another article is rejected or stands by the article it cites alone.
    assert _count(found, "not_confirmed_wrong") == (1, 2)
    assert _count(found, "not_confirmed_right") == (1, CASES - 2)
    assert _count(found, "caught.one_date") == (1, 2)
    assert _count(found, "false_alarm.one_date") == (1, CASES - 2)
    assert _count(found, "caught.several_dates") == (0, 0)
    assert _count(found, "no_version") == (0, CASES)
    assert _count(found, "quote_absent") == (1, CASES)
    assert _count(found, "not_stated") == (1, CASES)


def test_a_claim_is_checked_on_the_date_of_the_gold_amount_it_states() -> None:
    version = STORE.version("OLD900")
    assert version is not None
    claim = Claim(
        on=version.valid_from,
        version_id="NEW900",
        subject="taux",
        condition="",
        value="12",
        unit="%",
        quote=version.text,
    )
    from report_fakes import case

    gold = case("dev-implicit_date-0000").questions[0].propositions
    later = gold[0].model_copy(update={"on": gold[0].on.replace(year=2020), "value": "15"})

    # The claim cites today's version but states the 2012 amount: looked at on 2012.
    found = claims.check_stored(claim, (*gold, later), STORE)
    assert found.version == version
    assert found.verdict == "stands"
    # An amount of neither date stands on none, and an unknown version has no article.
    other = claim.model_copy(update={"value": "99"})
    assert claims.check_stored(other, (*gold, later), STORE).verdict == "rejected"
    unknown = claim.model_copy(update={"version_id": "NOWHERE"})
    assert claims.check_stored(unknown, gold, STORE).version is None


def test_a_claim_that_cannot_be_judged_is_not_confirmed_and_not_caught(tmp_path: Path) -> None:
    run_id = _runs(tmp_path)
    # The amount is right and in the article, but the quote is too short to show it.
    _edit(tmp_path, run_id, 0, quote="12")

    found = claims.replay("dev", root=tmp_path, corpus=STORE)

    assert _count(found, "cannot_judge") == (1, CASES)
    assert _count(found, "false_alarm") == (0, CASES - 2)
    assert _count(found, "not_confirmed_right") == (1, CASES - 2)
    assert _count(found, "not_confirmed_right.one_date") == (1, CASES - 2)


def _log(root: Path) -> list[dict[str, str]]:
    return [json.loads(x) for x in (root / "runs/test_access.log").read_text().splitlines()]


def test_the_test_split_needs_all_systems_a_reason_and_runs_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _runs(tmp_path, "test")
    before = len(_log(tmp_path))
    with pytest.raises(RoleError, match="--reason"):
        claims.write_section("test", " ", root=tmp_path, corpus=STORE)
    with pytest.raises(RoleError, match="current_text"):
        claims.write_section("test", "one look", root=tmp_path, corpus=STORE)
    assert len(_log(tmp_path)) == before

    # Only the order of the log and the read is under test here.
    seen: list[int] = []

    def watched(split: claims.Split, **kwargs: object) -> Replay:
        seen.append(len(_log(tmp_path)))
        return Replay(runs={}, figures={})

    monkeypatch.setattr(claims, "_runs", lambda root, split: {})
    monkeypatch.setattr(claims, "replay", watched)
    claims.write_section("test", "one look", root=tmp_path, corpus=STORE)

    assert seen == [before + 1]
    assert _log(tmp_path)[-1]["reason"] == "one look"
    with pytest.raises(RoleError, match="--again"):
        claims.write_section("test", "again", root=tmp_path, corpus=STORE)
    assert len(_log(tmp_path)) == before + 1
    section = claims.write_section("test", "two", root=tmp_path, corpus=STORE, again=True)
    assert _log(tmp_path)[-1]["reason"] == "two"
    assert [e.reason for e in section.earlier] == ["one look"]


def test_check_notices_a_changed_section_and_the_block_reads_it(tmp_path: Path) -> None:
    run_id = _runs(tmp_path)
    _edit(tmp_path, run_id, CASES - 1, value="41")
    claims.write_section("dev", None, root=tmp_path, corpus=STORE)
    assert claims.claims_problems(tmp_path, corpus=STORE) == []
    figures = claims.claims_figures(tmp_path)
    assert figures["claims.dev.single_pass.caught"].count == 1

    text = RENDERERS["claims"](Results(protocol_commit="c", figures=figures, verdicts={}))
    assert "| Single dated search (control) |" in text
    assert "50.0% (1/2)" in text
    assert "Not judged" in text
    assert "only if the quote itself states the amount" in text
    assert "Wrong answers with a claim not confirmed" in text
    assert "an amount of one date given for another passes" in text
    assert "with one date, caught 50.0% (1/2)" in text
    assert "with several dates, caught no case (0/0)" in text
    assert "Exploratory" not in text

    path = tmp_path / claims.CLAIMS_PATH
    content = json.loads(path.read_bytes())
    content["dev"]["figures"]["single_pass.caught"]["count"] = 0
    path.write_text(json.dumps(content))
    assert "dev section differs" in claims.claims_problems(tmp_path, corpus=STORE)[0]


def test_questions_about_several_dates_are_counted_apart(tmp_path: Path) -> None:
    run_id = _runs(tmp_path, right=CASES)
    loaded = load_gold("dev", tmp_path)
    assert loaded is not None
    first = loaded.cases[0]
    question = first.questions[0]
    later = question.propositions[0].model_copy(
        update={"on": date(2020, 1, 1), "value": "15", "version_id": "NEW900"}
    )
    question = question.model_copy(update={"propositions": (*question.propositions, later)})
    cases = {c.case_id: c for c in loaded.cases}
    cases[first.case_id] = first.model_copy(update={"questions": (question,)})
    items = read_items(tmp_path / "runs" / run_id, BenchItem)

    figures: dict[str, Figure] = {}
    claims._measure(figures, "single_pass", items, cases, STORE, (run_id,))

    # The answer gives the first amount only: wrong, and its one claim stands.
    several = figures["single_pass.caught.several_dates"]
    assert (several.count, several.n) == (0, 1)
    assert figures["single_pass.false_alarm.one_date"].n == CASES - 1
    assert figures["single_pass.false_alarm.several_dates"].n == 0

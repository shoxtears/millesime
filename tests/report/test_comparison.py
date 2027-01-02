"""The blocks the README opens with: the comparison with ordinary RAG, the hard questions,
the example and the decisions. All runs are fakes."""

import json
from datetime import date

import pytest
import report_fakes
from agent_fakes import LINES
from report_fakes import CASES, bench_run, case, case_id, project, roles
from test_report import both_sides, differences, full, make

from millesime.abstain.stored import Applied
from millesime.agent import evaluate
from millesime.agent.confirmatory import write_confirmatory
from millesime.answer.verifier import Versions
from millesime.demo.recordings import Recorded, Recordings, save_recordings
from millesime.report import comparison
from millesime.report.example import ExampleRow
from millesime.report.figure import Figure
from millesime.report.figures import Bar, Spec, figure_specs
from millesime.report.gold import extract_test_gold
from millesime.report.opening_tables import OPENING_RENDERERS
from millesime.report.plot import svg
from millesime.report.results import Results
from millesime.report.roles import BenchItem, RoleError, load_roles
from millesime.schema import Answer, BenchCase, Claim, GoldQuestion

NEW_BLOCKS = (
    "comparison",
    "comparison-detail",
    "figure-comparison",
    "challenge",
    "example",
    "decisions",
)
EXPLORATORY = ("current_text", "current_text_told")
ALL_SYSTEMS = ("closed_book", "current_text", "current_text_told", "single_pass", "agent")


@pytest.fixture
def root(tmp_path, monkeypatch):
    project(tmp_path)
    monkeypatch.chdir(tmp_path)
    document = tmp_path / "docs/EVALUATION.md"
    document.parent.mkdir()
    document.write_text(
        "".join(f"<!-- report:{name} -->\n<!-- /report -->\n\n" for name in NEW_BLOCKS)
    )
    return tmp_path


def blocks(root) -> dict[str, str]:
    text = (root / "docs/EVALUATION.md").read_text()
    return {
        name: text.split(f"<!-- report:{name} -->")[1].split("<!-- /report -->")[0]
        for name in NEW_BLOCKS
    }


def add_roles(root, **content: object) -> None:
    listed = json.loads((root / "reports/confirmatory.json").read_text())
    roles(root, **(listed | content))


def exploratory_runs(root, *, right: int) -> dict[str, str]:
    return {system: bench_run(root, system, "test", right=right) for system in EXPLORATORY}


def test_every_new_block_says_not_run_without_runs(root):
    make(root)

    written = blocks(root)
    assert "| The model without the law | not run | not run | not run |" in written["comparison"]
    assert "| Millésime | not run | not run | not run |" in written["comparison"]
    assert "added after the test set was opened" in written["comparison"]
    assert "not an error rate on everyday tax questions" in written["comparison"]
    assert "no lawyer reviewed the questions" in written["comparison"]
    assert "not run" in written["comparison-detail"]
    assert "not run" in written["challenge"]
    assert "not run" in written["decisions"]
    assert "not recorded" in written["example"]
    assert "comparison.svg" in written["figure-comparison"]
    assert "not run" in (root / "reports/figures/comparison.svg").read_text()
    assert differences(root) == []
    for name in ("comparison", "challenge", "example"):
        lowered = written[name].lower()
        assert not {"grounded", "recall@", "single pass"} & {
            word for word in ("grounded", "recall@", "single pass") if word in lowered
        }


def beside_a_registered_run(root, system: str) -> str:
    """An exploratory run under `system`, next to a registered one, which the gold needs."""
    run = bench_run(root, system, "test", right=1)
    registered = bench_run(
        root, "current_text_told" if system == "agent" else "agent", "test", right=1
    )
    roles(root, systems={"test": {"agent": [registered]}})
    extract_test_gold("report", root=root)
    roles(root, exploratory={"test": {system: run}})
    return run


@pytest.mark.parametrize("system", ["closed_book", "single_pass", "agent"])
def test_the_exploratory_role_refuses_another_system_on_test(root, system):
    beside_a_registered_run(root, system)

    with pytest.raises(RoleError, match="no exploratory role"):
        make(root)


def test_the_exploratory_role_refuses_an_unlisted_configuration(root):
    beside_a_registered_run(root, "current_text")
    (root / "data/confirmatory.json").unlink()

    with pytest.raises(RoleError, match="configuration"):
        make(root)


def test_the_exploratory_role_refuses_a_dirty_tree(root):
    run = beside_a_registered_run(root, "current_text")
    manifest = root / "runs" / run / "manifest.json"
    content = json.loads(manifest.read_text()) | {"git_dirty": True}
    manifest.write_text(json.dumps(content))

    with pytest.raises(RoleError, match="uncommitted"):
        make(root)


def challenge_cases(root, kinds=("transitional", "exception", "false_premise")):
    """Six cases, the kinds in turn; the file the report reads and the one the writer hashes."""
    cases = [
        case(case_id("challenge_eval", i)).model_copy(update={"notes": {"kind": kinds[i % 3]}})
        for i in range(CASES)
    ]
    content = "".join(c.model_dump_json() + "\n" for c in cases)
    for path in ("data/challenge/eval.jsonl", "data/bench/challenge_eval.jsonl"):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(content)


def challenge_run(root, system: str, *, right: int = 3, sample: int = 0, count: int = CASES) -> str:
    """A run on the hard questions whose configuration is listed, as the real ones are."""
    run = bench_run(root, system, "challenge_eval", right=right, sample=sample, count=count)
    arguments = evaluate.parse_arguments(["--system", system, "--split", "challenge_eval"])
    write_confirmatory(evaluate.configuration(arguments, root=root), root=root)
    return run


def test_a_challenge_run_of_an_unlisted_configuration_is_refused(root):
    challenge_cases(root)
    run = bench_run(root, "agent", "challenge_eval", right=1)
    roles(root, exploratory={"challenge_eval": {"agent": run}})

    with pytest.raises(RoleError, match="configuration"):
        make(root)


def test_a_challenge_run_set_up_otherwise_than_listed_is_refused(root):
    challenge_cases(root)
    run = challenge_run(root, "agent")
    path = root / "runs" / run / "config.json"
    content = json.loads(path.read_text())
    content["configuration"]["passages"] = 4
    path.write_text(json.dumps(content))
    roles(root, exploratory={"challenge_eval": {"agent": run}})

    with pytest.raises(RoleError, match="matches no configuration"):
        make(root)


@pytest.mark.parametrize("listed", [True, False], ids=["listed", "not listed"])
def test_a_second_challenge_run_of_a_system_is_refused(root, listed):
    challenge_cases(root)
    run = challenge_run(root, "agent")
    challenge_run(root, "agent", right=6, sample=1)
    roles(root, **({"exploratory": {"challenge_eval": {"agent": run}}} if listed else {}))

    with pytest.raises(RoleError, match="more than one run"):
        make(root)


def test_a_challenge_run_on_other_data_is_refused(root):
    challenge_cases(root)
    run = challenge_run(root, "agent")
    roles(root, exploratory={"challenge_eval": {"agent": run}})
    path = root / "data/challenge/eval.jsonl"
    path.write_text(path.read_text() + "\n")

    with pytest.raises(RoleError, match="other"):
        make(root)


def test_a_run_that_does_not_hold_every_case_is_refused(root):
    challenge_cases(root)
    run = challenge_run(root, "agent", right=1, count=2)
    roles(root, exploratory={"challenge_eval": {"agent": run}})

    with pytest.raises(RoleError, match="every case"):
        make(root)


def test_exploratory_roles_change_no_other_block_and_no_verdict(root):
    full(root)
    before = make(root)
    readme = (root / "README.md").read_text()
    drawn = {p.name: p.read_text() for p in (root / "reports/figures").glob("*.svg")}
    challenge_cases(root)
    add_roles(
        root,
        exploratory={
            "test": exploratory_runs(root, right=3),
            "challenge_eval": {s: challenge_run(root, s) for s in ALL_SYSTEMS},
        },
    )

    after = make(root)

    assert after["verdicts"] == before["verdicts"]
    changed = {k for k, v in before["figures"].items() if after["figures"].get(k) != v}
    # The exploratory runs are listed in the data file, which was written, not opened.
    assert not {k for k in changed if not k.startswith("comparison.")}
    assert (root / "README.md").read_text() == readme
    for name, text in drawn.items():
        if name != "comparison.svg":
            assert (root / "reports/figures" / name).read_text() == text
    assert differences(root) == []


def small_run(root, monkeypatch):
    """Case 0 is a comparison of 12 % and 10 %, case 5 has no amount to give."""

    def mixed(number_id: str) -> BenchCase:
        made = case(number_id)
        question = made.questions[0]
        first = question.propositions[0]
        if number_id.endswith("-0000"):
            second = first.model_copy(
                update={"on": date(2016, 1, 1), "version_id": "NEW900", "value": "10"}
            )
            asked = question.model_copy(update={"propositions": (first, second)})
            return made.model_copy(update={"category": "comparison", "questions": (asked,)})
        if number_id.endswith("-0005"):
            asked = GoldQuestion(
                question_id=question.question_id,
                prompt=question.prompt,
                action="refuse",
                propositions=(),
            )
            return made.model_copy(update={"category": "refusal", "questions": (asked,)})
        return made

    monkeypatch.setattr(report_fakes, "case", mixed)
    path = root / "data/bench/test.jsonl"
    path.write_text(
        "".join(mixed(case_id("test", i)).model_dump_json() + "\n" for i in range(CASES))
    )


def test_the_counts_of_a_small_run(root, monkeypatch):
    small_run(root, monkeypatch)
    both_sides(root, agent=6, single=2)
    systems = json.loads((root / "reports/confirmatory.json").read_text())["systems"]
    systems["test"]["closed_book"] = [bench_run(root, "closed_book", "test", right=0)]
    add_roles(root, systems=systems, exploratory={"test": exploratory_runs(root, right=3)})

    results = make(root)

    assert results["verdicts"]["h2"]["verdict"] != "supported"
    written = blocks(root)
    table = written["comparison"]
    assert "| The model without the law | 0.0% (0/5) | 100.0% (5/5) | 0.0% (0/5) |" in table
    assert "| Ordinary RAG (today's text) | 40.0% (2/5) | 60.0% (3/5) | 0.0% (0/5) |" in table
    # The winner is the single pass while H2 is not supported: one of two amounts is wrong.
    assert "| Millésime | 20.0% (1/5) | 80.0% (4/5) | 0.0% (0/5) |" in table
    assert "5 questions" in table
    # Millésime shows four wrong amounts where ordinary RAG shows three.
    ordinary = "Wrong amounts shown, Millésime against Ordinary RAG"
    assert f"{ordinary} (today's text): +20.0 points" in table
    assert f"{ordinary}, told its text is today's: +20.0 points" in table
    assert "Right amounts, Millésime against Ordinary RAG (today's text): -20.0 points" in table
    assert "compared by value and unit" in table
    detail = written["comparison-detail"]
    assert "only one of its two amounts is right" in detail
    assert "replaced since" in detail
    figures = results["figures"]
    assert figures["comparison.test.millesime.category.refusal.shown"]["count"] == 1
    assert figures["comparison.test.other.right"]["count"] == 4
    assert figures["comparison.test.millesime.category.comparison.wrong"]["count"] == 1
    assert figures["comparison.test.pairs.current_text.right.wrong"]["value"] == 1
    for arm in EXPLORATORY:
        assert figures[f"comparison.test.difference.{arm}.right"]["interval"] is not None
    # Its claims carry no asked date, so the protocol's score of them would mean nothing.
    assert "comparison.test.current_text.strict.grounded" not in figures
    assert figures["comparison.test.current_text_told.strict.grounded"]["n"] == 6
    assert "| Ordinary RAG (today's text) | not applicable | not applicable |" in detail
    assert "has no score of the protocol" in detail
    # Cases 1 to 4 have one date each and a text that was replaced; the comparison stays out.
    assert figures["comparison.test.millesime.validity.replaced.right"]["n"] == 4
    assert "Comparison questions are left out" in detail


def test_an_answer_the_safety_layer_withholds_is_no_answer(root, monkeypatch):
    full(root)

    def withholds_all(gate, sample0, sample1, *, store: Versions) -> Applied:
        refused = Answer(action="refuse", claims=(), reason="withheld")
        ids = [f"{case_id('test', i)}-q" for i in range(CASES)]
        return Applied(dict.fromkeys(ids, refused), ())

    monkeypatch.setattr(comparison, "apply_gate", withholds_all)

    figures = make(root)["figures"]

    assert figures["comparison.test.safe.none"]["count"] == CASES
    assert figures["comparison.test.safe.right"]["count"] == 0
    assert "with the safety layer" in blocks(root)["comparison-detail"]


def test_the_hard_questions_by_kind_of_trap(root):
    both_sides(root, agent=6, single=2)
    challenge_cases(root)
    add_roles(
        root,
        exploratory={
            "challenge_eval": {s: challenge_run(root, s) for s in ("single_pass", "agent")}
        },
    )

    make(root)

    written = blocks(root)["challenge"]
    assert "| Millésime | 50.0% (3/6) [11.8, 88.2] |" in written
    # The system H2 did not pick is run here, and each system run is reported.
    assert "| Agent (not served) | " in written
    assert "| Ordinary RAG (today's text) | not run | not run | not run |" in written
    assert "| Question with a false premise |" in written
    assert "6 cases, 6 of them with an amount to give." in written
    assert "one case moves a share by about 17 points" in written
    assert "read by a model, not by a lawyer" in written


def test_the_figure_has_a_bar_for_each_arm_that_ran(root):
    both_sides(root, agent=6, single=2)
    add_roles(
        root,
        exploratory={"test": {"current_text": exploratory_runs(root, right=3)["current_text"]}},
    )
    make(root)

    results = Results.model_validate_json((root / "reports/results.json").read_text())
    spec = next(s for s in figure_specs(root, results, load_roles(root)) if s.name == "comparison")

    assert [spec.rows[bar.row] for bar in spec.bars] == ["Ordinary RAG (today's text)", "Millésime"]
    drawn = (root / "reports/figures/comparison.svg").read_text()
    assert "The model without the law" in drawn
    assert "not run" in drawn


def recorded(root, *, value="12"):
    """One recorded date: ordinary search declines, Millésime answers `value` percent."""
    bench_run(root, "single_pass", "dev", right=1, count=1)
    path = next((root / "runs").glob("*dev*/items.jsonl"))
    base = next(iter(BenchItem.model_validate_json(path.read_text()).outcomes.values()))
    claim = Claim(
        version_id="OLD900",
        on=date(2012, 3, 1),
        subject="taux",
        condition="",
        value=value,
        unit="%",
        quote=LINES["OLD900"],
    )
    shown = base.model_copy(update={"answer": Answer(action="answer", claims=(claim,))})
    declined = base.model_copy(update={"answer": Answer(action="refuse", reason="x")})
    entry = Recorded(
        id="farm-deficits@2012-03-01",
        question="q",
        today=date(2026, 8, 5),
        shipped=shown,
        second=None,
        current_text=declined,
    )
    save_recordings(Recordings(system="single_pass", entries=(entry,)), root / "demo/recorded.json")


def stated(root, **changes: str) -> None:
    entry = {
        "date": "2012-03-01",
        "version_id": "OLD900",
        "value": "12",
        "unit": "%",
        "quote": LINES["OLD900"],
    }
    path = root / "demo/example_law.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"farm-deficits": [entry | changes]}))


@pytest.mark.parametrize(
    ("value", "shown"), [("12", "12 %"), ("40", "wrong: 40 %")], ids=["right", "wrong"]
)
def test_the_example_compares_each_answer_with_the_law(root, value, shown):
    recorded(root, value=value)
    stated(root)

    make(root)

    row = f"| 2012-03-01 | 12 % | no answer (declined) | {shown} |"
    assert row in blocks(root)["example"]
    assert differences(root) == []


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"quote": "le taux est fixé à 12 % partout"}, "quote is not in the text"),
        ({"version_id": "NEW900"}, "not the version in force"),
        ({"value": "13"}, "does not hold 13"),
    ],
    ids=["quote", "date", "amount"],
)
def test_a_wrong_entry_of_the_law_file_stops_the_build(root, changes, reason):
    recorded(root)
    stated(root, **changes)

    with pytest.raises(RoleError, match=reason):
        make(root)


def test_a_recorded_date_without_an_amount_stops_the_build(root):
    recorded(root)

    with pytest.raises(RoleError, match="states no amount"):
        make(root)


def test_the_decisions_say_what_was_chosen(root):
    full(root)

    make(root)

    written = blocks(root)["decisions"]
    assert "| Agent against single pass | agent |" in written
    assert "| Tuned against base embedder | not decided |" in written
    assert "| Reranker |" in written
    assert "| Safety layer |" in written
    assert "median cost" in written


def test_the_decisions_say_the_safety_layer_is_off_when_no_gate_is_shipped(root):
    full(root)
    (root / "reports/shipped.json").write_text('{"gate": null}')

    make(root)

    assert "| Safety layer | off | H4 " in blocks(root)["decisions"]


def test_a_narrow_part_of_a_bar_is_named_in_whole_words():
    parts = (("right", 0.9), ("wrong", 0.07), ("none", 0.03))
    spec = Spec(
        name="comparison",
        title="t",
        caption="c",
        x_label="",
        rows=("a",),
        bars=(Bar(row=0, parts=parts),),
    )

    assert "wrong 7%, no answer 3%" in svg(spec)


def test_a_difference_of_nothing_names_no_direction(root):
    both_sides(root, agent=6, single=3)
    add_roles(root, exploratory={"test": exploratory_runs(root, right=3)})

    make(root)

    table = blocks(root)["comparison"]
    assert "(today's text): 0.0 points" in table
    assert "-0.0" not in table


def test_a_hard_question_without_an_amount_reads_shown_or_not(root, monkeypatch):
    original = report_fakes.case

    def premise(number_id: str) -> BenchCase:
        made = original(number_id)
        if not number_id.startswith("challenge_eval") or not number_id.endswith(("2", "5")):
            return made
        question = made.questions[0]
        asked = GoldQuestion(
            question_id=question.question_id,
            prompt=question.prompt,
            action="refuse",
            propositions=(),
        )
        return made.model_copy(update={"category": "refusal", "questions": (asked,)})

    monkeypatch.setattr(report_fakes, "case", premise)
    monkeypatch.setattr("test_comparison.case", premise)
    both_sides(root, agent=6, single=2)
    # Cases 2 and 5 are the two false premises: the kinds take turns.
    challenge_cases(root)
    add_roles(
        root,
        exploratory={"challenge_eval": {"single_pass": challenge_run(root, "single_pass")}},
    )

    make(root)

    written = blocks(root)["challenge"]
    row = next(line for line in written.splitlines() if "false premise |" in line)
    assert row.count("no amount to give |") == 3
    assert "answer shown 2, not shown 0" in row
    assert "| Millésime | 50.0% (2/4)" in written
    assert "6 cases, 4 of them with an amount to give." in written
    assert "about 25 points" in written


SHORT_BLOCKS = ("headline", "comparison-short", "hard-short", "dates-short")


def short(figures: dict[str, Figure], verdict: str = "supported") -> dict[str, str]:
    h2 = {"verdict": verdict, "cost_ratio": 1.5}
    results = Results(protocol_commit="c", figures=figures, verdicts={"h2": h2})
    return {name: OPENING_RENDERERS[name](results) for name in SHORT_BLOCKS}


def counted(count: int, n: int) -> Figure:
    return Figure(value=round(count / n, 6), n=n, count=count, method="share")


def test_the_short_blocks_carry_the_numbers_of_the_figures():
    test = "comparison.test"
    hard = "comparison.challenge_eval"
    figures = {
        f"{test}.millesime.right": counted(196, 205),
        f"{test}.other.right": counted(191, 205),
        f"{test}.current_text.right": counted(27, 205),
        f"{test}.current_text.wrong": counted(50, 205),
        f"{hard}.millesime.right": counted(21, 25),
        f"{hard}.millesime.wrong": counted(3, 25),
        f"{hard}.current_text.right": counted(14, 25),
        f"{hard}.current_text.wrong": counted(2, 25),
        f"{hard}.other.right": counted(18, 25),
        f"{hard}.millesime.kind.transitional.right": counted(4, 7),
        "dates.right": counted(37, 40),
        "dates.wrong_with_confidence": Figure(value=2, n=40, method="count"),
        "latency.agent.question_median_s": Figure(value=20.4, n=205, method="median"),
        "latency.single_pass.question_median_s": Figure(value=9.6, n=205, method="median"),
    }

    written = short(figures)

    assert "On 205 questions" in written["headline"]
    assert "right amount 96% of the time" in written["headline"]
    assert "gives it 13% of the time, and a wrong amount in 24%." in written["headline"]
    table = written["comparison-short"]
    single = "| Single search of the law on that date | 93.2% (191/205) |"
    assert table.index(single) < table.index("| Millésime | 95.6% (196/205) |")
    assert "adds 5 right answers of 205" in table
    assert (
        "at 1.50 times the median cost per case and a median per question of 20 s against 10 s."
        in table
    )
    assert "On 25 hard questions, too few for a rate" in written["hard-short"]
    assert "A single dated search gets 18 right." in written["hard-short"]
    assert "gets 21 right and shows 3 wrong amounts" in written["hard-short"]
    assert "gets 14 right and shows 2 wrong, as many" in written["hard-short"]
    assert "4 of 7 right" in written["hard-short"]
    assert "in 37 of 40 unseen questions; 2 of the 3 misses" in written["dates-short"]

    behind = short(figures | {f"{test}.millesime.right": counted(190, 205)})["comparison-short"]
    assert "gets 191 right and the agent 190 of 205" in behind
    assert "most of the gain" not in behind

    lost = short(figures, "not_supported")["comparison-short"]
    assert "Single search" not in lost
    assert "The agent adds" not in lost
    assert "added after the test set was opened" in lost


def test_the_short_blocks_say_not_run_when_a_figure_is_missing():
    for text in short({}).values():
        assert "not run" in text


def test_the_hero_alt_text_holds_the_results_and_stops_when_the_picture_differs():
    figures = {
        "comparison.test.millesime.right": counted(400, 417),
        "comparison.test.current_text.right": counted(54, 417),
    }
    rows = tuple(
        ExampleRow(on=on, law=law, millesime=law, ordinary="wrong: 127 677 €")
        for on, law in (
            ("2000-12-31", "350 000 F"),
            ("2009-01-01", "101 300 €"),
            ("2024-08-08", "125 419 €"),
        )
    )
    results = Results(protocol_commit="c", figures=figures, verdicts={}, example=rows)

    written = OPENING_RENDERERS["hero"](results)

    assert "Millésime is right for 96%, the same model on today&#x27;s law for 13%." in written
    assert 'src="docs/media/hero-light.png"' in written
    changed = figures | {"comparison.test.current_text.right": counted(60, 417)}
    with pytest.raises(RoleError, match="shows 13%, the results give 14%"):
        OPENING_RENDERERS["hero"](results.model_copy(update={"figures": changed}))
    for missing in ({"example": ()}, {"figures": {}}):
        assert "not run" in OPENING_RENDERERS["hero"](results.model_copy(update=missing))

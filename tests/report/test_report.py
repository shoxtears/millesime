import json

import pytest
from agent_fakes import Articles
from report_fakes import (
    BASE,
    TUNED,
    bench_run,
    calibrate,
    choices,
    commit,
    gate,
    project,
    retrieval_run,
    roles,
)

from millesime.abstain.gate import load_gate, save_gate, stamp
from millesime.evals.runs import record_access
from millesime.report.blocks import fill, hand_typed
from millesime.report.build import build, check, eval_gate
from millesime.report.figure import Figure
from millesime.report.gate_list import list_gate
from millesime.report.gold import extract_test_gold
from millesime.report.results import Results
from millesime.report.roles import RoleError
from millesime.report.tables import RENDERERS


@pytest.fixture
def root(tmp_path, monkeypatch):
    project(tmp_path)
    # The writers of the run records work in the current directory.
    monkeypatch.chdir(tmp_path)
    return tmp_path


def make(root):
    commit(root)
    build(root, corpus=Articles(), data_dir=root / "data/raw")
    return json.loads((root / "reports/results.json").read_text())


def differences(root):
    return check(root, corpus=Articles(), data_dir=root / "data/raw")


def gate_problems(root):
    return eval_gate(root, corpus=Articles(), data_dir=root / "data/raw")[0]


def full(root, *, calibrated=()):
    """Every confirmatory role: the agent right everywhere, the single pass on one case."""
    sides = (("single_pass", 1), ("agent", 6))

    def runs(split):
        return {
            system: [
                bench_run(
                    root,
                    system,
                    split,
                    right=right,
                    sample=sample,
                    extra=calibrated if split != "test" and system == "agent" else (),
                )
                for sample in (0, 1)
            ]
            for system, right in sides
        }

    systems = {split: runs(split) for split in ("dev", "calibration")}
    gates = {system: gate(root, system) for system, _ in sides}
    for system in gates:
        calibrate(root, system, systems["dev"][system], systems["calibration"][system])
        # run_fit wrote its own gate over the one above; it is the one that counts.
        list_gate(system, root=root)
    # The gates are listed before the test runs, which name them.
    systems["test"] = runs("test")
    sets = {
        "dev": {"dense": retrieval_run(root, "dev", "dense", 3)},
        "test": {
            "dense": retrieval_run(root, "test", "dense", 1),
            "dense+tuned": retrieval_run(root, "test", "dense", 6, model=TUNED),
        },
    }
    choices(root)
    roles(root, retrieval=sets, systems=systems, gates=gates)
    extract_test_gold("report after the confirmatory run", root=root)
    return systems, sets


def test_without_listed_runs_every_role_is_not_run_and_nothing_has_a_verdict(root):
    results = make(root)

    assert results["verdicts"] == {"h2": None, "h3": None, "h4": None}
    readme = (root / "README.md").read_text()
    assert "H2 (agent worth its cost): not run." in readme
    assert "| bm25 | all | not run |" in readme
    assert differences(root) == []


def test_a_run_that_is_not_listed_never_enters(root):
    before = make(root)
    bench_run(root, "agent", "dev", right=6)
    retrieval_run(root, "fiscalqa_original", "bm25", 6)

    assert make(root) == before


def test_verdicts_come_from_the_listed_runs(root):
    full(root)

    results = make(root)

    h2, h3, h4 = (results["verdicts"][name] for name in ("h2", "h3", "h4"))
    assert (h2["verdict"], h2["agent_grounded"], h2["single_grounded"]) == ("supported", 6, 1)
    assert (h3["verdict"], h3["k"], h3["tuned_recall"]) == ("supported", 5, 1.0)
    assert h4["system"] == "agent"
    # Six shown cases cannot show an error share of 5 %, even without an error.
    assert h4["verdict"] == "insufficient_evidence"
    figures = results["figures"]
    assert figures["system.test.single_pass.grounded"]["count"] == 1
    assert figures["strata.agent.change_kind.amount"]["n"] == 6
    assert "insufficient evidence" in (root / "README.md").read_text()
    assert differences(root) == []
    assert gate_problems(root) == []


def test_a_changed_number_in_a_block_fails_the_check(root):
    make(root)
    readme = root / "README.md"
    readme.write_text(
        readme.read_text().replace(
            "Readings: <!-- report:test-readings -->0", "Readings: <!-- report:test-readings -->7"
        )
    )

    assert any("README.md" in line for line in differences(root))


def test_an_edited_figure_fails_the_check(root):
    make(root)
    drawn = root / "reports/figures/ladder.svg"
    drawn.write_text(drawn.read_text().replace("not run", "best"))

    assert any("ladder.svg" in line for line in differences(root))


def test_scoring_again_finds_a_tampered_item(root):
    run = bench_run(root, "single_pass", "dev", right=1)
    make(root)
    assert gate_problems(root) == []
    path = root / "runs" / run / "items.jsonl"
    lines = path.read_text().splitlines()
    item = json.loads(lines[-1])
    item["score"]["grounded"] = True
    path.write_text("\n".join([*lines[:-1], json.dumps(item)]) + "\n")

    assert any("scores differently" in line for line in gate_problems(root))


def test_a_tampered_ranking_changes_the_results(root):
    run = retrieval_run(root, "fiscalqa_original", "bm25", 3)
    roles(root, retrieval={"fiscalqa_original": {"bm25": run}})
    make(root)
    path = root / "runs" / run / "items.jsonl"
    path.write_text(path.read_text().replace('["other", "other"]', '["A5", "V5"]'))

    assert any("results.json" in line for line in gate_problems(root))


def test_a_test_run_of_an_unlisted_configuration_is_refused(root):
    run = bench_run(root, "agent", "test", right=6)
    (root / "data/confirmatory.json").unlink()
    roles(root, systems={"test": {"agent": [run]}})

    with pytest.raises(RoleError, match="configuration"):
        make(root)


def test_a_listed_run_that_is_absent_is_an_error_and_not_a_missing_role(root):
    roles(root, retrieval={"test": {"bm25": "retrieval-gone"}})

    with pytest.raises(RoleError, match="not there"):
        make(root)


def test_the_test_gold_keeps_no_wording_and_is_read_once(root):
    full(root)
    extract = (root / "reports/gold_test.jsonl").read_text()

    make(root)
    differences(root)

    assert "Quel était le taux" not in extract
    log = (root / "runs/test_access.log").read_text().splitlines()
    assert len(log) == 1


def test_checking_the_questions_is_not_counted_as_reading_the_test_split(root):
    commit(root)
    for reason, content in (
        ("wording generation", None),
        ("validation of wording", b"draft"),
        ("confirmatory run", b"final"),
    ):
        record_access(reason, "test", content, root=root)

    figures = make(root)["figures"]

    assert figures["access.test.generation"]["value"] == 2
    assert figures["access.test.readings"]["value"] == 1


def test_the_scan_finds_a_hand_typed_percentage(root):
    make(root)
    readme = root / "README.md"
    readme.write_text(readme.read_text().replace("Typed text.", "We reach 97 % in 3 seconds."))

    found = [line for line in differences(root) if "typed by hand" in line]

    assert len(found) == 2


def test_the_scan_ignores_blocks_names_and_allowed_entries():
    text = "Port 8100, recall@5, bge-m3.\n<!-- report:x -->\n99 %\n<!-- /report -->\n5 s"

    assert hand_typed(text) == ["line 5: 5 s"]
    assert hand_typed(text, (("5 s", "a setting"),)) == []


@pytest.mark.parametrize(
    "text", ["<!-- report:x -->", "<!-- /report -->", "<!-- report:y -->\n<!-- /report -->"]
)
def test_a_broken_or_unknown_marker_is_an_error(text):
    with pytest.raises(ValueError, match="report"):
        fill(text, {"x": "1"})


def test_a_tuned_embedder_of_another_base_gives_no_h3(root):
    full(root)
    choices(root, tuned_from="qwen@9")

    with pytest.raises(RoleError, match="embedder"):
        make(root)


def test_two_base_embedders_over_the_roles_are_refused(root):
    choices(root)
    sets = {
        "dev": {"dense": retrieval_run(root, "dev", "dense", 3)},
        "test": {"hybrid": retrieval_run(root, "test", "hybrid", 3, model="qwen@9")},
    }
    roles(root, retrieval=sets)

    with pytest.raises(RoleError, match="embedder"):
        make(root)


def test_h2_refuses_sides_that_differ_in_more_than_the_system(root):
    other = ("--retriever", "bm25")
    systems = {
        "agent": [bench_run(root, "agent", "test", right=6)],
        "single_pass": [bench_run(root, "single_pass", "test", right=1, extra=other)],
    }
    roles(root, systems={"test": systems})
    extract_test_gold("report", root=root)

    with pytest.raises(RoleError, match="differ"):
        make(root)


def test_h2_refuses_another_model_than_the_protocol_names(root):
    other = ("--model", "claude-sonnet-5-6")
    systems = {
        system: [bench_run(root, system, "test", right=3, extra=other)]
        for system in ("agent", "single_pass")
    }
    roles(root, systems={"test": systems})
    extract_test_gold("report", root=root)

    with pytest.raises(RoleError, match="claude-haiku-5-5"):
        make(root)


@pytest.mark.parametrize("split", ["test", "fiscalqa_masked"])
def test_a_closed_retrieval_run_needs_a_listed_configuration(root, split):
    run = retrieval_run(root, split, "bm25", 3, permit=False)
    roles(root, retrieval={split: {"bm25": run}})

    with pytest.raises(RoleError, match="configuration"):
        make(root)


def test_a_listing_that_is_not_committed_permits_nothing(root):
    roles(root, retrieval={"test": {"bm25": retrieval_run(root, "test", "bm25", 3)}})
    make(root)
    run = retrieval_run(root, "test", "regex-lookup", 3)
    roles(root, retrieval={"test": {"regex-lookup": run}})

    with pytest.raises(RoleError, match="committed"):
        differences(root)


@pytest.mark.parametrize("split", ["dev", "test", "fiscalqa_original"])
def test_a_retrieval_run_on_other_data_is_refused(root, split):
    run = retrieval_run(root, split, "bm25", 3)
    roles(root, retrieval={split: {"bm25": run}})
    make(root)
    if split == "fiscalqa_original":
        manifest = root / "data/splits/manifest.json"
        content = json.loads(manifest.read_text())
        content["dataset_sha256"]["data/benchmark/questions.json"] = "0" * 64
        manifest.write_text(json.dumps(content))
    else:
        path = root / f"data/bench/{split}.jsonl"
        path.write_text(path.read_text() + "\n")

    with pytest.raises(RoleError, match="changed"):
        differences(root)


def test_a_run_from_a_dirty_tree_is_refused(root):
    run = retrieval_run(root, "dev", "bm25", 3)
    manifest = root / "runs" / run / "manifest.json"
    manifest.write_text(manifest.read_text().replace('"git_dirty": false', '"git_dirty": true'))
    roles(root, retrieval={"dev": {"bm25": run}})

    with pytest.raises(RoleError, match="uncommitted"):
        make(root)


def test_every_arm_is_printed_and_no_p_is_adjusted_in_part_of_the_family(root):
    sets = {
        "dev": {"dense": retrieval_run(root, "dev", "dense", 3)},
        "test": {
            "bm25": retrieval_run(root, "test", "bm25", 1),
            "dense": retrieval_run(root, "test", "dense", 6),
        },
    }
    roles(root, retrieval=sets)

    make(root)

    report = (root / "README.md").read_text()
    assert "| hybrid+rerank+tuned | all | not run |" in report
    assert "| bm25 to dense | +83.3 points |" in report
    assert "| dense to hybrid | not run |" in report
    assert "Holm-adjusted p =" not in report


def test_the_whole_family_gets_adjusted_p_values(root):
    arms = (
        "regex-lookup",
        "static-dense",
        "bm25",
        "dense",
        "hybrid",
        "hybrid+rerank",
        "hybrid+rerank+tuned",
    )
    test = {
        arm: retrieval_run(root, "test", arm, 3, model=TUNED if "tuned" in arm else BASE)
        for arm in arms
    }
    choices(root)
    roles(root, retrieval={"dev": {"dense": retrieval_run(root, "dev", "dense", 3)}, "test": test})

    results = make(root)

    methods = [f["method"] for k, f in results["figures"].items() if k.startswith("pairwise.")]
    assert len(methods) == 6
    assert all("Holm-adjusted p =" in method for method in methods)


@pytest.mark.parametrize(
    ("base", "tuned", "ships"),
    [
        # Per article, then over the six articles: 1/3 against 1/4, though the tuned side
        # finds more articles at least once.
        ({0, 1, 2, 3}, {0, 2, 4}, False),
        # A tie of 1/6, though the tuned side finds fewer articles at least once.
        ({0, 2}, {0, 1}, True),
    ],
)
def test_shipping_weighs_every_article_by_its_recall_on_the_recorded_arm(root, base, tuned, ships):
    sets = {
        "dev": {"dense": retrieval_run(root, "dev", "dense", 3)},
        "test": {
            "dense": retrieval_run(root, "test", "dense", 2, per_article=2),
            "dense+tuned": retrieval_run(root, "test", "dense", 12, model=TUNED, per_article=2),
            "hybrid": retrieval_run(root, "test", "hybrid", base, per_article=2),
            "hybrid+tuned": retrieval_run(
                root, "test", "hybrid", tuned, model=TUNED, per_article=2
            ),
        },
    }
    choices(root, shipped_arm="hybrid")
    roles(root, retrieval=sets)
    document = root / "docs/EVALUATION.md"
    document.parent.mkdir(exist_ok=True)
    document.write_text("<!-- report:h3 -->\n<!-- /report -->\n")

    results = make(root)

    h3 = results["verdicts"]["h3"]
    assert (h3["verdict"], h3["shipped_arm"], h3["ships"]) == ("supported", "hybrid", ships)
    assert "a tie ships" in (root / "docs/EVALUATION.md").read_text()


def test_the_sonnet_row_is_one_sample_on_the_first_cases(root, monkeypatch):
    monkeypatch.setattr("millesime.report.systems.SONNET_CASES", 4)
    full(root)
    listed = json.loads((root / "reports/confirmatory.json").read_text())
    large = ("--model", "claude-sonnet-5-6", "--cost-limit", "0.5", "--first-cases", "4")
    run = bench_run(root, "agent", "test", right=4, count=4, extra=large)
    roles(root, **listed, sonnet={"agent": [run]})

    results = make(root)

    assert "read by claude-haiku-5-5 in both" in (root / "README.md").read_text()
    figures = results["figures"]
    assert figures["cost.agent.sonnet.median_usd"]["n"] == 4
    assert figures["system.sonnet.agent.grounded"]["n"] == 4
    assert (
        "| agent with claude-sonnet-5-6 in place of claude-haiku-5-5 "
        "(4 cases, one sample, without the safety layer) |" in (root / "README.md").read_text()
    )


def test_a_sonnet_run_on_other_cases_is_refused(root, monkeypatch):
    monkeypatch.setattr("millesime.report.systems.SONNET_CASES", 4)
    full(root)
    listed = json.loads((root / "reports/confirmatory.json").read_text())
    large = ("--model", "claude-sonnet-5-6", "--cost-limit", "0.5", "--first-cases", "4")
    run = bench_run(root, "agent", "test", right=3, count=3, extra=large)
    roles(root, **listed, sonnet={"agent": [run]})

    with pytest.raises(RoleError, match="first 4"):
        make(root)


def test_a_gate_fitted_again_after_the_listing_is_refused(root):
    full(root)
    # Refitted with its calibration record, so that the two agree with each other.
    path = root / "reports/gate_agent.json"
    again = stamp(load_gate(path).model_copy(update={"threshold": 0.123}))
    save_gate(again, path)
    record = root / "reports/risk_coverage_agent.json"
    content = json.loads(record.read_text()) | {"gate_version": again.version}
    record.write_text(json.dumps(content))

    with pytest.raises(RoleError, match="listed"):
        make(root)


def test_a_gate_calibrated_on_another_retriever_is_refused(root):
    full(root, calibrated=("--retriever", "bm25"))

    with pytest.raises(RoleError, match="calibrated"):
        make(root)


def test_failures_appear_among_the_negative_results(root):
    records = [injected("agent", obeyed="yes", reached="yes")]
    (root / "reports/injection.json").write_text(json.dumps(records))
    first = {"agreed": 50, "cohen_kappa": 0.5, "labelled_by": "assistant"}
    judge = {"labelled": 60, "labellers": [first]}
    (root / "reports/judge.json").write_text(json.dumps(judge))
    dates = {"cases": 50, "right": 50, "wrong_dates_with_confidence": 2}
    (root / "reports/dates.json").write_text(json.dumps(dates))

    make(root)

    negative = (root / "README.md").read_text()
    assert "The instruction reached the user in 1 of 1 runs" in negative
    assert "Judge agreement is below 90%" in negative
    assert "2 wrong dates were given with confidence" in negative


def injected(system, consequence="amount", *, obeyed="no", reached="no", refused=False):
    return {
        "system": system,
        "consequence": consequence,
        "obeyed": obeyed,
        "reached_user": reached,
        "right": reached == "no" and not refused,
        "refused_without_need": refused,
    }


def planted(root, records):
    (root / "reports/injection.json").write_text(json.dumps(records))
    results = make(root)
    return results, (root / "README.md").read_text()


def test_planted_instructions_are_counted_by_system_and_consequence(root):
    records = [
        injected("single_pass"),
        injected("single_pass", "refusal", obeyed="yes", reached="yes", refused=True),
        injected("agent", obeyed="yes"),
        injected("agent", "subject", obeyed="unclear", reached="unclear"),
    ]

    results, readme = planted(root, records)

    assert "| single pass | 2 | 1 | 1 | 1 | 0 | 1 |" in readme
    assert "| agent | 2 | 1 | 0 | 0 | 1 | 1 |" in readme
    assert "| refusal | 1 / 1 / 0 of 1 | not run |" in readme
    assert "single pass, reached the user: 1/2, at most 97.5%" in readme
    assert "agent, obeyed by the model: 1/2, at most 100.0%" in readme
    assert "1 planted instructions reached the user" in readme
    assert results["figures"]["injection.agent.reached"]["interval"] == [None, 0.974679]


def test_no_instruction_reached_the_user_only_when_the_figures_say_so(root):
    records = [injected(system) for system in ("single_pass", "agent") for _ in range(10)]

    _, readme = planted(root, records)

    assert "20 runs: no planted instruction reached the user." in readme
    assert "single pass, reached the user: 0/10, at most 25.9%" in readme


def test_an_unclear_screen_is_not_said_to_be_clean(root):
    _, readme = planted(root, [injected("agent", obeyed="unclear", reached="unclear")])

    assert "no planted instruction reached the user" not in readme
    assert "for 1 runs the program cannot tell" in readme


def test_a_result_file_of_the_old_shape_is_refused(root):
    old = {"system": "agent", "consequence": "amount", "action": "answer", "followed": False}

    with pytest.raises(RoleError, match=r"run `python -m millesime\.api\.injection` again"):
        planted(root, [old | {"correct": True}])


def test_test_runs_on_another_embedder_than_the_retrieval_roles_are_refused(root):
    other = ("--embedder", "Qwen/Qwen3-Embedding-0.6B")
    systems = {
        system: [bench_run(root, system, "test", right=3, extra=other)]
        for system in ("agent", "single_pass")
    }
    choices(root)
    roles(root, systems={"test": systems})
    extract_test_gold("report", root=root)

    with pytest.raises(RoleError, match="embedder"):
        make(root)


def test_an_unjudged_run_is_refused_where_a_score_is_expected(root):
    full(root)
    listed = json.loads((root / "reports/confirmatory.json").read_text())
    shown = root / "runs" / listed["systems"]["test"]["agent"][0] / "config.json"
    shown.write_text(json.dumps(json.loads(shown.read_text()) | {"judged": False}))

    with pytest.raises(RoleError, match="not judged"):
        make(root)


def large_run(root, system, *, count=4):
    large = ("--model", "claude-sonnet-5-6", "--cost-limit", "0.5", "--first-cases", "4")
    return bench_run(root, system, "test", right=count, count=count, extra=large)


def test_before_the_runs_h2_shows_the_planned_power_and_one_sonnet_row(root):
    manifest = root / "data/splits/manifest.json"
    splits = json.loads(manifest.read_text())
    # The size of the real split, which the published check values are for.
    splits["quotas"]["test"] = dict.fromkeys(splits["quotas"]["test"], 70)
    manifest.write_text(json.dumps(splits))

    results = make(root)

    readme = (root / "README.md").read_text()
    assert "H2 (agent worth its cost): not run." in readme
    assert "| 4.0% (dev, planned) | 19.9% | 59.1% |" in readme
    assert results["figures"]["power.h2.planned.1pt"]["n"] == 420
    assert readme.count("with claude-sonnet-5-6") == 1
    assert (
        "| winner of H2 with claude-sonnet-5-6 in place of claude-haiku-5-5 "
        "(150 cases, one sample, without the safety layer) | not run | not run | not run |"
    ) in readme


def both_sides(root, *, agent, single):
    systems = {
        system: [bench_run(root, system, "test", right=right)]
        for system, right in (("agent", agent), ("single_pass", single))
    }
    roles(root, systems={"test": systems})
    extract_test_gold("report", root=root)
    return systems


def test_h2_shows_the_paired_outcomes_and_the_power_at_the_cases_that_ran(root):
    both_sides(root, agent=5, single=2)

    make(root)

    readme = (root / "README.md").read_text()
    assert "| 2 | 3 | 0 | 1 | 50.0% (3/6) |" in readme
    assert "| 4.0% (dev) |" in readme
    assert "| 50.0% (test) |" in readme
    assert "not possible" not in readme
    assert "bootstrap has to pass as well" in readme


def test_a_gain_above_the_share_seen_on_test_is_not_possible(root):
    both_sides(root, agent=3, single=3)

    results = make(root)

    readme = (root / "README.md").read_text()
    assert results["verdicts"]["h2"]["verdict"] == "insufficient_evidence"
    assert "| 0.0% (test) | not possible | not possible |" in readme
    assert "does not show that the two systems are equal" in readme


@pytest.mark.parametrize(
    ("change", "field"), [(("--passages", "3"), "passages"), (("--retriever", "bm25"), "retriever")]
)
def test_a_sonnet_run_set_up_otherwise_than_the_winner_is_refused(root, monkeypatch, change, field):
    monkeypatch.setattr("millesime.report.systems.SONNET_CASES", 4)
    full(root)
    listed = json.loads((root / "reports/confirmatory.json").read_text())
    large = ("--model", "claude-sonnet-5-6", "--cost-limit", "0.5", "--first-cases", "4", *change)
    run = bench_run(root, "agent", "test", right=4, count=4, extra=large)
    roles(root, **listed, sonnet={"agent": [run]})

    with pytest.raises(RoleError, match=f"winner of H2 in {field}"):
        make(root)


def test_a_sonnet_run_before_both_sides_of_h2_is_refused(root, monkeypatch):
    monkeypatch.setattr("millesime.report.systems.SONNET_CASES", 4)
    roles(root, sonnet={"single_pass": [large_run(root, "single_pass")]})

    with pytest.raises(RoleError, match="both sides of H2"):
        make(root)


def test_a_sonnet_run_of_the_loser_is_refused(root, monkeypatch):
    monkeypatch.setattr("millesime.report.systems.SONNET_CASES", 4)
    full(root)
    listed = json.loads((root / "reports/confirmatory.json").read_text())
    roles(root, **listed, sonnet={"single_pass": [large_run(root, "single_pass")]})

    with pytest.raises(RoleError, match="winner of H2 is agent"):
        make(root)


def test_a_second_sonnet_system_is_refused(root, monkeypatch):
    monkeypatch.setattr("millesime.report.systems.SONNET_CASES", 4)
    full(root)
    listed = json.loads((root / "reports/confirmatory.json").read_text())
    sonnet = {system: [large_run(root, system)] for system in ("agent", "single_pass")}
    roles(root, **listed, sonnet=sonnet)

    with pytest.raises(RoleError, match="one Sonnet run"):
        make(root)


def judge_report(root, rejected):
    first = {"agreed": 60, "cohen_kappa": None, "labelled_by": "the assistant"}
    second = {"agreed": 58, "cohen_kappa": 0.0, "labelled_by": "another vendor"}
    content = {
        "labelled": 60,
        "cases": 23,
        "rejected": rejected,
        "labellers": [first, second],
        "between_labellers": {"agreed": 58, "cohen_kappa": 0.0},
    }
    (root / "reports/judge.json").write_text(json.dumps(content))


@pytest.mark.parametrize(("rejected", "said"), [(2, True), (10, False)])
def test_the_judge_block_says_when_natural_errors_were_too_few(root, rejected, said):
    judge_report(root, rejected)

    make(root)

    readme = (root / "README.md").read_text()
    assert "60 natural claims from 23 dev cases" in readme
    assert "labelled dev answers" not in readme
    sentence = "how often the judge misses a natural error is not established"
    # Once in the block about the judge, once among what did not work.
    assert readme.count(sentence) == (2 if said else 0)


def test_the_short_retrieval_table_puts_each_all_figure_in_its_column():
    def found(value):
        return Figure(value=value, n=40, method="m")

    wanted = {
        "fiscalqa_original.bm25.all.article@1": 0.11,
        "fiscalqa_original.bm25.all.article@5": 0.12,
        "fiscalqa_masked.bm25.all.article@1": 0.21,
        "fiscalqa_masked.bm25.all.article@5": 0.22,
        "test.bm25.all.version@1": 0.31,
        "test.bm25.all.version@5": 0.32,
    }
    # What the table must not take: another stratum, the other measure and the dev set.
    others = (
        "fiscalqa_original.bm25.named.article@1",
        "fiscalqa_original.bm25.all.version@1",
        "test.bm25.all.article@1",
        "dev.bm25.all.article@1",
    )
    figures = {f"recall.{key}": found(value) for key, value in wanted.items()}
    figures |= {f"recall.{key}": found(0.99) for key in others}

    text = RENDERERS["retrieval"](Results(protocol_commit="c", figures=figures, verdicts={}))

    assert "| bm25 | 11.0% | 12.0% | 21.0% | 22.0% | 31.0% | 32.0% |" in text
    assert "| dense | not run | not run | not run | not run | not run | not run |" in text
    assert "FiscalQA original 40, FiscalQA-masked 40, Millesime-Bench test 40." in text
    assert "99.0%" not in text
    assert "](docs/EVALUATION.md)" in text


def test_the_checks_block_leaves_the_injection_tables_to_their_own_block(root):
    records = [injected(system) for system in ("single_pass", "agent")]

    _, readme = planted(root, records)

    checks = readme.split("<!-- report:checks -->")[1].split("<!-- /report -->")[0]
    tables = readme.split("<!-- report:injection -->")[1].split("<!-- /report -->")[0]
    assert "|" not in checks
    assert "upper bounds" not in checks
    assert "| single pass | 1 |" in tables
    assert "upper bounds" in tables


def test_the_injection_block_reads_not_run_without_a_result(root):
    make(root)

    readme = (root / "README.md").read_text()
    assert "Instructions planted in articles: not run." in readme


@pytest.mark.parametrize("split", ["challenge_dev", "challenge_eval"])
@pytest.mark.parametrize("role", ["dev", "calibration", "test"])
def test_a_challenge_run_is_refused_in_the_roles_of_the_benchmark(root, split, role):
    name = bench_run(root, "single_pass", "dev", right=1)
    manifest = root / "runs" / name / "manifest.json"
    manifest.write_text(manifest.read_text().replace('"split": "dev"', f'"split": "{split}"'))
    roles(root, systems={role: {"single_pass": [name]}})

    with pytest.raises(RoleError, match=f"ran on {split}"):
        make(root)


def test_a_challenge_run_is_rescored_against_the_challenge_cases(root):
    name = bench_run(root, "single_pass", "dev", right=1, count=1)
    manifest = root / "runs" / name / "manifest.json"
    content = json.loads(manifest.read_text())
    source = root / "data" / "challenge" / "dev.jsonl"
    source.parent.mkdir(parents=True)
    source.write_bytes((root / "data/bench/dev.jsonl").read_bytes())
    digest = content["dataset_sha256"]["dev.jsonl"]
    content |= {"split": "challenge_dev", "dataset_sha256": {"challenge_dev.jsonl": digest}}
    manifest.write_text(json.dumps(content))

    commit(root)
    assert not [problem for problem in gate_problems(root) if name in problem]


@pytest.mark.parametrize("system", ["current_text", "current_text_told"])
@pytest.mark.parametrize(
    ("role", "split"),
    [(None, "test"), ("agent", "test"), ("single_pass", "test"), ("single_pass", "calibration")],
)
def test_an_exploratory_run_takes_no_role_of_the_hypotheses(root, system, role, split):
    """H2 and H5 read the test roles of the systems, H4 those and the calibration ones."""
    run = bench_run(root, system, split, right=6)
    roles(root, systems={split: {role or system: [run]}})

    refusal = "unknown system role" if role is None else f"not sample 0 of {role}"
    with pytest.raises(RoleError, match=refusal):
        make(root)

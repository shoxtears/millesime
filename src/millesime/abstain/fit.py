"""Fit the gate on dev and FiscalQA original, and set its threshold on calibration.

`python -m millesime.abstain.fit --system single_pass --runs <run dirs, samples 0 and 1 of dev
and of fiscalqa> --calibration <run dirs, samples 0 and 1>`

Writes `reports/gate_<system>.json`, `reports/risk_coverage_<system>.json` and the entry of
the system in `reports/abstention_dev.json`. No model is called.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import psycopg
from pydantic import JsonValue

from millesime.abstain.gate import Row, calibrated_for, fit, losses, save_gate, stamp
from millesime.abstain.stored import Pair, Run, bench_rows, fiscal_rows, pairs
from millesime.abstain.threshold import choose_threshold, curve
from millesime.answer.verifier import Versions
from millesime.config import Settings
from millesime.data.corpus import FiscalQuestion, load_questions
from millesime.evals.fiscalqa import Nugget, load_nuggets
from millesime.evals.runs import load_split
from millesime.schema import BenchCase, Category
from millesime.store.query import Store

_ANSWERABLE: frozenset[Category] = frozenset({"explicit_twin", "implicit_date", "comparison"})
_FISCAL_NOTE = (
    "FiscalQA has no claim-level gold. An error there is a shown answer that misses a required "
    "nugget of the public rubric, a pattern or number search over the rendered text. It counts "
    "incomplete answers as errors and misses wrong claims that sit beside the expected number."
)


def run_fit(
    system: str,
    run_dirs: Sequence[Path],
    calibration_dirs: Sequence[Path],
    *,
    store: Versions,
    dev_cases: Sequence[BenchCase],
    questions: Sequence[FiscalQuestion],
    nuggets: Mapping[str, Sequence[Nugget]],
    root: Path = Path("."),
) -> None:
    fitting = pairs(run_dirs, system)
    if "dev" not in fitting or not set(fitting) <= {"dev", "fiscalqa"}:
        raise ValueError(f"--runs takes dev and optionally fiscalqa runs, got {sorted(fitting)}")
    calibration = pairs(calibration_dirs, system)
    if set(calibration) != {"calibration"}:
        raise ValueError(f"--calibration takes calibration runs, got {sorted(calibration)}")

    used_pairs = [*fitting.values(), *calibration.values()]
    commit = _one_commit([run for pair in used_pairs for run in (pair.first, pair.second)])
    configurations = {calibrated_for(pair.first.configuration) for pair in used_pairs}
    if len(configurations) != 1:
        raise ValueError(
            "the fitting and calibration runs ran with different settings: "
            + " and ".join(sorted(c.model_dump_json() for c in configurations))
        )

    article = {case.case_id: case.cid or case.case_id for case in dev_cases}
    dev = bench_rows(fitting["dev"], store, article)
    rows: dict[str, list[Row]] = {"dev": dev}
    if "fiscalqa" in fitting:
        rows["fiscalqa"] = fiscal_rows(fitting["fiscalqa"], store, questions, nuggets)
    sets = {"dev": dev}
    if "fiscalqa" in rows:
        sets = {"dev+fiscalqa": dev + rows["fiscalqa"], **sets}

    judged = {unit for _, _, unit in dev}
    gates = {name: fit(used, system=system, judged_on=judged) for name, used in sets.items()}
    # The protocol fits on both sources; the dev fit is reported beside it.
    name = next(iter(sets))

    cases, ids = _calibration_cases(calibration["calibration"])
    held = bench_rows(calibration["calibration"], store, ids)
    answerable = {case for case, category in cases.items() if category in _ANSWERABLE}
    chosen_gate = choose_threshold(gates[name], held, answerable=answerable)
    (configuration,) = configurations
    recorded = {"configuration": configuration, "git_commit": commit}
    gate = stamp(chosen_gate.model_copy(update=recorded))

    reports = root / "reports"
    save_gate(gate, reports / f"gate_{system}.json")
    points = curve(gate, held, answerable=answerable)
    _write_json(
        reports / f"risk_coverage_{system}.json",
        {
            "system": system,
            "gate_version": gate.version,
            "threshold": gate.threshold,
            "cases": len(cases),
            "answerable_cases": len(answerable),
            "runs": _run_ids(calibration),
            "points": [point.model_dump(mode="json") for point in points],
        },
    )

    path = reports / "abstention_dev.json"
    report: dict[str, JsonValue] = json.loads(path.read_text()) if path.exists() else {}
    fits: dict[str, JsonValue] = {}
    for label, used in sets.items():
        chosen = gates[label]
        single_class = len({error for features, error, _ in used if not features.violations}) < 2
        measured = None if single_class else losses(used, judged_on=judged)
        fits[label] = {
            "model_beats_constant": measured is not None and measured.model < measured.constant,
            "features": list(chosen.features),
            "coefficients_on_standardised_features": dict(
                zip(chosen.features, chosen.weights, strict=True)
            ),
            "intercept": chosen.intercept,
            "dev_loao_log_loss": None if measured is None else measured.model_dump(mode="json"),
        }
    entry: dict[str, JsonValue] = {
        "gate_version": gate.version,
        "threshold": gate.threshold,
        "gate_fitted_on": name,
        "runs": _run_ids(fitting),
        "rows": {label: _counts(used) for label, used in [*rows.items(), ("calibration", held)]},
        "fits": fits,
        "fiscalqa_error_label": _FISCAL_NOTE,
    }
    report[system] = entry
    _write_json(path, report)


def _one_commit(runs: Sequence[Run]) -> str:
    """A change of code between two runs would be fitted as if it were signal."""
    commits: dict[str, list[str]] = {}
    for run in runs:
        commits.setdefault(run.manifest.git_commit, []).append(run.manifest.run_id)
    if len(commits) != 1:
        raise ValueError(
            "the fitting and calibration runs ran at different commits: "
            + "; ".join(f"{commit}: {', '.join(ids)}" for commit, ids in sorted(commits.items()))
        )
    return next(iter(commits))


def _calibration_cases(pair: Pair) -> tuple[dict[str, Category], dict[str, str]]:
    """Categories by case id, and each case as its own unit."""
    cases: dict[str, Category] = {
        item.score.case_id: item.score.category for item in pair.first.items if item.score
    }
    return cases, {case: case for case in cases}


def _counts(rows: Sequence[Row]) -> dict[str, JsonValue]:
    clean = [error for features, error, _ in rows if not features.violations]
    return {"rows": len(rows), "errors": sum(clean), "with_violation": len(rows) - len(clean)}


def _run_ids(found: Mapping[str, Pair]) -> list[JsonValue]:
    return [run.manifest.run_id for pair in found.values() for run in (pair.first, pair.second)]


def _write_json(path: Path, content: Mapping[str, JsonValue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", required=True, choices=("single_pass", "agent"))
    parser.add_argument("--runs", required=True, nargs="+", type=Path)
    parser.add_argument("--calibration", required=True, nargs="+", type=Path)
    arguments = parser.parse_args()
    settings = Settings.load()
    with psycopg.connect(settings.database_url, autocommit=True) as connection:
        run_fit(
            arguments.system,
            arguments.runs,
            arguments.calibration,
            store=Store(connection),
            dev_cases=load_split("dev"),
            questions=load_questions(settings.data_dir),
            nuggets=load_nuggets(settings.data_dir),
        )
    for name in ("gate", "risk_coverage"):
        print(f"reports/{name}_{arguments.system}.json")
    print("reports/abstention_dev.json")


if __name__ == "__main__":
    main()

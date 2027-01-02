"""Write the report, or compare it with what is committed."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from millesime.report.blocks import fill, hand_typed
from millesime.report.claims import claims_problems
from millesime.report.corpus import Corpus
from millesime.report.figures import Spec, figure_specs
from millesime.report.opening_tables import OPENING_RENDERERS
from millesime.report.palette import OUTCOMES, STYLES
from millesime.report.plot import svg
from millesime.report.rescore import rescore
from millesime.report.results import RESULTS_PATH, Results, build_results
from millesime.report.roles import load_roles
from millesime.report.route import route_problems
from millesime.report.tables import RENDERERS, block

FIGURES = Path("reports/figures")
FIGURE_MANIFEST = FIGURES / "manifest.json"
README = Path("README.md")
DOCUMENTS = (README, Path("docs/EVALUATION.md"))


@dataclass(frozen=True)
class _Report:
    results: Results
    specs: list[Spec]
    documents: dict[Path, str]
    """Each document with its blocks filled."""


def build(root: Path, *, corpus: Corpus, data_dir: Path) -> None:
    report = _assemble(root, corpus, data_dir)
    (root / FIGURES).mkdir(parents=True, exist_ok=True)
    (root / RESULTS_PATH).write_text(report.results.text())
    manifest: dict[str, dict[str, str]] = {}
    for spec in report.specs:
        drawn = svg(spec)
        (root / FIGURES / f"{spec.name}.svg").write_text(drawn)
        manifest[spec.name] = {"data_sha256": _data_hash(spec), "svg_sha256": _hash(drawn)}
    (root / FIGURE_MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    for path, text in report.documents.items():
        (root / path).write_text(text)


def check(root: Path, *, corpus: Corpus, data_dir: Path) -> list[str]:
    """One line per difference between the committed files and what the records give now."""
    report = _assemble(root, corpus, data_dir)
    problems = _results_differ(root, report.results)
    problems += _figures_differ(root, report.specs)
    problems += route_problems(root, corpus=corpus)
    problems += claims_problems(root, corpus=corpus)
    for path, text in report.documents.items():
        if (root / path).read_text() != text:
            problems.append(f"{path}: a generated block differs; run `make report`")
    readme = root / README
    if readme.is_file():
        problems += [
            f"{README} {found} is typed by hand" for found in hand_typed(readme.read_text())
        ]
    return problems


def eval_gate(root: Path, *, corpus: Corpus, data_dir: Path) -> tuple[list[str], str]:
    """Problems, and a line that says what was looked at."""
    rescored = rescore(root, corpus=corpus)
    problems = rescored.problems + _results_differ(
        root, build_results(root, corpus=corpus, data_dir=data_dir)
    )
    summary = (
        f"{len(rescored.checked)} run(s) scored again, {len(rescored.skipped)} without a "
        "stored score to compare with"
    )
    return problems, summary


def _assemble(root: Path, corpus: Corpus, data_dir: Path) -> _Report:
    results = build_results(root, corpus=corpus, data_dir=data_dir)
    specs = figure_specs(root, results, load_roles(root))
    renderers = RENDERERS | OPENING_RENDERERS
    contents = {name: render(results) for name, render in renderers.items()}
    documents: dict[Path, str] = {}
    for path in DOCUMENTS:
        if (root / path).is_file():
            documents[path] = fill((root / path).read_text(), {**contents, **_images(specs, path)})
    return _Report(results, specs, documents)


def _images(specs: list[Spec], document: Path) -> Mapping[str, str]:
    up = "../" * (len(document.parts) - 1)
    return {
        f"figure-{spec.name}": block(
            f"![{spec.title}]({up}{FIGURES.as_posix()}/{spec.name}.svg)", spec.caption
        )
        for spec in specs
    }


def _results_differ(root: Path, results: Results) -> list[str]:
    path = root / RESULTS_PATH
    if path.is_file() and path.read_text() == results.text():
        return []
    return [f"{RESULTS_PATH} differs from what the run records give; run `make report`"]


def _figures_differ(root: Path, specs: list[Spec]) -> list[str]:
    """By the data they were drawn from and the file as written: drawing again could differ
    in the last bits from one platform to another."""
    path = root / FIGURE_MANIFEST
    manifest: dict[str, dict[str, str]] = json.loads(path.read_text()) if path.is_file() else {}
    problems: list[str] = []
    for spec in specs:
        drawn = root / FIGURES / f"{spec.name}.svg"
        found = manifest.get(spec.name, {})
        if (
            found.get("data_sha256") != _data_hash(spec)
            or not drawn.is_file()
            or found.get("svg_sha256") != _hash(drawn.read_text())
        ):
            problems.append(f"{drawn.relative_to(root)} is out of date; run `make report`")
    return problems


def _data_hash(spec: Spec) -> str:
    # Bars and their colours enter only where a figure has them: the others keep their hash.
    data = spec.model_dump_json(exclude=None if spec.bars else {"bars"})
    colours = json.dumps(OUTCOMES, sort_keys=True) if spec.bars else ""
    return _hash(data + json.dumps(STYLES, sort_keys=True) + colours)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()

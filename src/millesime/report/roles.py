"""`reports/confirmatory.json`: the runs that count, by role, and what each must look like.

`data/confirmatory.json` says which configurations may run on the test split; this file says
which records of finished runs the report reads. A run that is not named here never enters a
figure.
"""

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from millesime.agent.confirmatory import CONFIRMATORY_PATH, Configuration
from millesime.agent.outcome import Outcome
from millesime.evals.cases import CaseScore
from millesime.evals.judge import Verdict
from millesime.evals.runs import RunManifest
from millesime.retrieval.arms import ARMS

ROLES_PATH = Path("reports/confirmatory.json")
RetrievalSet = Literal["fiscalqa_original", "fiscalqa_masked", "dev", "test"]
SystemSplit = Literal["fiscalqa", "dev", "calibration", "test"]
RETRIEVAL_SETS: tuple[RetrievalSet, ...] = get_args(RetrievalSet)
# The tuned embedder is not an arm of its own except behind the reranker.
TUNED = "+tuned"
RETRIEVAL_ROLES = (*ARMS, "dense+tuned", "hybrid+tuned")
SYSTEM_ROLES = ("closed_book", "single_pass", "agent")


class Roles(BaseModel, frozen=True):
    """Run ids. A system role lists sample 0 and, where the gate needs it, sample 1."""

    model_config = ConfigDict(extra="forbid")

    retrieval: dict[RetrievalSet, dict[str, str]] = {}
    systems: dict[SystemSplit, dict[str, tuple[str, ...]]] = {}
    sonnet: dict[str, tuple[str, ...]] = {}
    """The final system with the larger model, on the first cases of the test split."""
    gates: dict[str, str] = {}
    """Per system, the path of its committed `reports/gate_<system>.json`."""


class RetrievalItem(BaseModel, frozen=True):
    question_id: str
    stratum: str
    on: date
    gold: tuple[str, str]
    ranked: tuple[tuple[str, str], ...]


class BenchItem(BaseModel, frozen=True):
    case_id: str
    category: str
    cost_nanousd: int
    latency_ms: int
    outcomes: dict[str, Outcome]
    score: CaseScore
    verdicts: tuple[Verdict, ...]


class FiscalItem(BaseModel, frozen=True):
    qid: str
    response_text: str
    outcome: Outcome


class RoleError(Exception):
    """A listed run that is absent or is not what its role says."""


def load_roles(root: Path) -> Roles:
    path = root / ROLES_PATH
    return Roles.model_validate_json(path.read_bytes()) if path.is_file() else Roles()


def run_directory(root: Path, run_id: str) -> Path:
    directory = root / "runs" / run_id
    if not (directory / "manifest.json").is_file():
        raise RoleError(f"{ROLES_PATH} names a run that is not there: {run_id}")
    return directory


def read_manifest(directory: Path) -> RunManifest:
    return RunManifest.model_validate_json((directory / "manifest.json").read_bytes())


def read_items[T: BaseModel](directory: Path, kind: type[T]) -> list[T]:
    content = (directory / read_manifest(directory).results_path).read_bytes()
    # split, not splitlines: a text may contain U+2028.
    return [kind.model_validate_json(line) for line in content.split(b"\n") if line]


def retrieval_runs(root: Path, roles: Roles) -> dict[RetrievalSet, dict[str, list[RetrievalItem]]]:
    """The items of every listed retrieval run. Arms of one set must hold the same questions."""
    found: dict[RetrievalSet, dict[str, list[RetrievalItem]]] = {}
    for name, arms in roles.retrieval.items():
        questions: set[tuple[str, date, tuple[str, str]]] | None = None
        models: dict[str, tuple[str, ...]] = {}
        for role in sorted(arms, key=_position):
            if role not in RETRIEVAL_ROLES:
                raise RoleError(f"unknown retrieval role: {role}")
            directory = run_directory(root, arms[role])
            manifest = read_manifest(directory)
            arm = role if role in ARMS else role.removesuffix(TUNED)
            _expect(manifest, arm=arm, split=name)
            models[role] = manifest.model_ids
            items = read_items(directory, RetrievalItem)
            asked = {(item.question_id, item.on, item.gold) for item in items}
            if questions is not None and asked != questions:
                raise RoleError(f"{arms[role]} holds other questions than the other arms of {name}")
            questions = asked
            found.setdefault(name, {})[role] = items
        for role, ids in models.items():
            base = role.removesuffix(TUNED)
            if role != base and base in models and models[base][:1] == ids[:1]:
                raise RoleError(f"{arms[role]} is listed as tuned but used the base embedder")
    return found


def system_directories(
    root: Path, run_ids: Sequence[str], *, system: str, split: str, model: str | None = None
) -> list[Path]:
    """Position in the list is the sample. A test run must come from a permitted configuration."""
    directories: list[Path] = []
    for sample, run_id in enumerate(run_ids):
        directory = run_directory(root, run_id)
        manifest = read_manifest(directory)
        _expect(manifest, arm=manifest.arm, split=split)
        if manifest.arm.split(":")[0] != system or manifest.seed != sample:
            raise RoleError(f"{run_id} is not sample {sample} of {system}")
        if model is not None and manifest.model_ids[:1] != (model,):
            raise RoleError(f"{run_id} did not use {model}")
        if split == "test" and not _permitted(root, run_id, system, sample):
            raise RoleError(f"{run_id} matches no configuration of {CONFIRMATORY_PATH}")
        directories.append(directory)
    return directories


class _Permitted(BaseModel):
    configurations: tuple[Configuration, ...] = ()


def _permitted(root: Path, run_id: str, system: str, sample: int) -> bool:
    path = root / CONFIRMATORY_PATH
    if not path.is_file():
        return False
    listed = _Permitted.model_validate_json(path.read_bytes()).configurations
    return any(
        c.system == system and c.sample == sample and run_id.endswith(f"-{c.digest}")
        for c in listed
    )


def _expect(manifest: RunManifest, *, arm: str, split: str) -> None:
    if (manifest.arm, manifest.split) != (arm, split):
        raise RoleError(
            f"{manifest.run_id} is {manifest.arm} on {manifest.split}, listed as {arm} on {split}"
        )


def _position(role: str) -> int:
    return RETRIEVAL_ROLES.index(role) if role in RETRIEVAL_ROLES else len(RETRIEVAL_ROLES)

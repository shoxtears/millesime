"""`reports/confirmatory.json`: the runs that count, by role, and what each must look like.

`data/confirmatory.json` says which configurations may run on the test split; this file says
which records of finished runs the report reads. A run that is not named here never enters a
figure.
"""

import hashlib
import json
import subprocess
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from millesime.agent.common import MODEL
from millesime.agent.confirmatory import CONFIRMATORY_PATH, EXPLORATORY, Configuration
from millesime.agent.outcome import Outcome
from millesime.evals.cases import CaseScore
from millesime.evals.confirmatory import RetrievalConfiguration
from millesime.evals.judge import Verdict
from millesime.evals.runs import RunManifest
from millesime.retrieval.arms import ARMS

ROLES_PATH = Path("reports/confirmatory.json")
CHOICES_PATH = Path("reports/choices.json")
EXTRACT_PATH = Path("reports/gold_test.jsonl")
_CLOSED_SETS = ("test", "fiscalqa_masked")
_WITHOUT_EMBEDDER = ("regex-lookup", "bm25")
_QUESTIONS = "data/benchmark/questions.json"
RetrievalSet = Literal["fiscalqa_original", "fiscalqa_masked", "dev", "test"]
SystemSplit = Literal["fiscalqa", "dev", "calibration", "test"]
ExploratorySplit = Literal["test", "challenge_eval"]
RETRIEVAL_SETS: tuple[RetrievalSet, ...] = get_args(RetrievalSet)
# The tuned embedder is not an arm of its own except behind the reranker.
TUNED = "+tuned"
RETRIEVAL_ROLES = (*ARMS, "dense+tuned", "hybrid+tuned")
SYSTEM_ROLES = ("closed_book", "single_pass", "agent")
# On test the three systems of the hypotheses are read from their registered roles only.
EXPLORATORY_ROLES: dict[ExploratorySplit, tuple[str, ...]] = {
    "test": EXPLORATORY,
    "challenge_eval": ("closed_book", *EXPLORATORY, "single_pass", "agent"),
}


class Roles(BaseModel, frozen=True):
    """Run ids. A system role lists sample 0 and, where the gate needs it, sample 1."""

    model_config = ConfigDict(extra="forbid")

    retrieval: dict[RetrievalSet, dict[str, str]] = {}
    systems: dict[SystemSplit, dict[str, tuple[str, ...]]] = {}
    sonnet: dict[str, tuple[str, ...]] = {}
    """The final system with the larger model, on the first cases of the test split."""
    gates: dict[str, str] = {}
    """Per system, the path of its committed `reports/gate_<system>.json`."""
    exploratory: dict[ExploratorySplit, dict[str, str]] = {}
    """Per system one run of sample 0, for the comparison with ordinary RAG and the hard
    questions. It decides no hypothesis."""


class Choices(BaseModel, frozen=True):
    """`reports/choices.json`: what was decided on dev, committed before the test set is opened.

    The figures behind each choice may stand beside these keys.
    """

    base_embedder: str
    """`EmbedderSpec.key`, as are the two below."""
    tuned_embedder: str | None = None
    tuned_from: str | None = None
    """The embedder the tuned one was trained from."""
    h3_k: int
    shipped_arm: str


class GateEntry(BaseModel, frozen=True):
    """One gate listed under `gates` in `data/confirmatory.json`."""

    system: str
    version: str


class RetrievalItem(BaseModel, frozen=True):
    question_id: str
    stratum: str
    on: date
    gold: tuple[str, str]
    ranked: tuple[tuple[str, str], ...]


class SpentItem(BaseModel, frozen=True):
    """What every bench record holds, judged or not."""

    case_id: str
    cost_nanousd: int
    latency_ms: int


class BenchItem(SpentItem, frozen=True):
    """A case of a judged run."""

    category: str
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


def load_choices(root: Path) -> Choices | None:
    path = root / CHOICES_PATH
    return Choices.model_validate_json(path.read_bytes()) if path.is_file() else None


def run_directory(root: Path, run_id: str) -> Path:
    """A run that counts: it is there and was made from a committed tree."""
    directory = root / "runs" / run_id
    if not (directory / "manifest.json").is_file():
        raise RoleError(f"{ROLES_PATH} names a run that is not there: {run_id}")
    if read_manifest(directory).git_dirty:
        raise RoleError(f"{run_id} was run with uncommitted changes")
    return directory


def committed(root: Path, key: str) -> list[JsonValue]:
    """The entries of `data/confirmatory.json` as of HEAD: an uncommitted one permits nothing."""
    command = ["git", "-C", str(root), "show", f"HEAD:{CONFIRMATORY_PATH.as_posix()}"]
    done = subprocess.run(command, capture_output=True, check=False)
    if done.returncode != 0:
        return []
    return TypeAdapter(dict[str, list[JsonValue]]).validate_json(done.stdout).get(key, [])


def permitted(root: Path, run_id: str) -> Configuration:
    """The committed configuration of a test system run, found by the digest in its id."""
    for entry in committed(root, "configurations"):
        configuration = Configuration.model_validate(entry)
        if run_id.endswith(f"-{configuration.digest}"):
            return configuration
    raise RoleError(f"{run_id} matches no configuration of the committed {CONFIRMATORY_PATH}")


def read_manifest(directory: Path) -> RunManifest:
    return RunManifest.model_validate_json((directory / "manifest.json").read_bytes())


class _Judged(BaseModel):
    judged: bool = True


def is_judged(directory: Path) -> bool:
    """A second sample says `judged: false`; records from before that were all judged."""
    path = directory / "config.json"
    return not path.is_file() or _Judged.model_validate_json(path.read_bytes()).judged


def read_items[T: BaseModel](directory: Path, kind: type[T]) -> list[T]:
    if kind is BenchItem and not is_judged(directory):
        raise RoleError(f"{directory.name} was not judged: it holds no score")
    content = (directory / read_manifest(directory).results_path).read_bytes()
    # split, not splitlines: a text may contain U+2028.
    return [kind.model_validate_json(line) for line in content.split(b"\n") if line]


def retrieval_runs(root: Path, roles: Roles) -> dict[RetrievalSet, dict[str, list[RetrievalItem]]]:
    """The items of every listed retrieval run. Arms of one set must hold the same questions."""
    found: dict[RetrievalSet, dict[str, list[RetrievalItem]]] = {}
    for name, arms in roles.retrieval.items():
        questions: set[tuple[str, date, tuple[str, str]]] | None = None
        for role in sorted(arms, key=_position):
            if role not in RETRIEVAL_ROLES:
                raise RoleError(f"unknown retrieval role: {role}")
            directory = run_directory(root, arms[role])
            manifest = read_manifest(directory)
            arm = role if role in ARMS else role.removesuffix(TUNED)
            _expect(manifest, arm=arm, split=name)
            _unchanged(root, manifest, name)
            if name in _CLOSED_SETS:
                _permitted_retrieval(root, manifest)
            items = read_items(directory, RetrievalItem)
            asked = {(item.question_id, item.on, item.gold) for item in items}
            if questions is not None and asked != questions:
                raise RoleError(f"{arms[role]} holds other questions than the other arms of {name}")
            questions = asked
            found.setdefault(name, {})[role] = items
    _one_pair_of_embedders(root, roles)
    return found


def _unchanged(root: Path, manifest: RunManifest, split: str) -> None:
    """The run must be on the data that the split holds now."""
    name = "questions.json" if split == "fiscalqa_original" else f"{split}.jsonl"
    extract = root / EXTRACT_PATH
    if split == "fiscalqa_original":
        splits = json.loads((root / "data/splits/manifest.json").read_bytes())
        current = splits["dataset_sha256"][_QUESTIONS]
    elif split == "test" and extract.is_file():
        current = json.loads(extract.read_bytes().split(b"\n", 1)[0])["source_sha256"]
    else:
        # Bytes only: hashing is not a reading of a closed split.
        path = root / "data" / "bench" / name
        current = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    if manifest.dataset_sha256.get(name) != current:
        raise RoleError(f"{manifest.run_id}: {name} changed since the run, or is not there")


def _permitted_retrieval(root: Path, manifest: RunManifest) -> None:
    for entry in committed(root, "retrieval"):
        c = RetrievalConfiguration.model_validate(entry)
        models = tuple(m for m in (c.embedder, c.reranker) if m is not None)
        if (
            manifest.run_id.endswith(f"-{c.digest}")
            and c.arm == manifest.arm
            and models == manifest.model_ids
        ):
            return
    raise RoleError(
        f"{manifest.run_id} matches no configuration of the committed {CONFIRMATORY_PATH}"
    )


def _one_pair_of_embedders(root: Path, roles: Roles) -> None:
    """One base embedder and one tuned from it, one reranker, over every retrieval role."""
    base: set[str] = set()
    tuned: set[str] = set()
    rerankers: set[str] = set()
    for arms in roles.retrieval.values():
        for role, run_id in arms.items():
            arm = role.removesuffix(TUNED) if role not in ARMS else role
            models = read_manifest(root / "runs" / run_id).model_ids
            if arm not in _WITHOUT_EMBEDDER:
                (tuned if role.endswith(TUNED) else base).add(models[0])
            if "rerank" in arm:
                rerankers.add(models[-1])
    if len(base) > 1 or len(tuned) > 1 or len(rerankers) > 1:
        raise RoleError(
            "the retrieval roles mix models: base embedder "
            f"{sorted(base)}, tuned embedder {sorted(tuned)}, reranker {sorted(rerankers)}"
        )
    choices = load_choices(root)
    if choices is None:
        if tuned:
            raise RoleError(f"{CHOICES_PATH} must say which embedder the tuned one comes from")
        return
    if base - {choices.base_embedder}:
        raise RoleError(f"the base embedder of {CHOICES_PATH} is not the one of the runs")
    if tuned and (
        tuned != {choices.tuned_embedder}
        or choices.tuned_from != choices.base_embedder
        or tuned == base
    ):
        raise RoleError(
            f"the tuned embedder of the runs is not one {CHOICES_PATH} says was tuned "
            "from the base embedder"
        )


def system_directories(
    root: Path,
    run_ids: Sequence[str],
    *,
    system: str,
    split: str,
    model: str | None = None,
    first_cases: int | None = None,
) -> list[Path]:
    """Position in the list is the sample. A test run must come from a permitted configuration."""
    if split == "test":
        model = model or MODEL
    directories: list[Path] = []
    for sample, run_id in enumerate(run_ids):
        directory = run_directory(root, run_id)
        manifest = read_manifest(directory)
        if manifest.split != split:
            raise RoleError(f"{run_id} ran on {manifest.split}, listed on {split}")
        if manifest.arm.split(":")[0] != system or manifest.seed != sample:
            raise RoleError(f"{run_id} is not sample {sample} of {system}")
        if model is not None and manifest.model_ids[:1] != (model,):
            raise RoleError(f"{run_id} did not use {model}")
        if split == "test":
            _as_listed(root, permitted(root, run_id), manifest, (system, sample, first_cases))
        elif split == "challenge_eval":
            _as_committed(root, directory, manifest, system)
        directories.append(directory)
    return directories


class _Stored(BaseModel):
    """What `config.json` of a run keeps of the configuration it ran."""

    configuration: Configuration


def _as_committed(root: Path, directory: Path, manifest: RunManifest, system: str) -> None:
    """A run on the hard questions has no digest in its id: its stored configuration must be
    one that the committed list holds."""
    path = directory / "config.json"
    if not path.is_file():
        raise RoleError(f"{manifest.run_id} keeps no configuration")
    stored = _Stored.model_validate_json(path.read_bytes()).configuration
    listed = [Configuration.model_validate(e) for e in committed(root, "configurations")]
    if stored not in listed:
        raise RoleError(
            f"{manifest.run_id} matches no configuration of the committed {CONFIRMATORY_PATH}"
        )
    _as_listed(root, stored, manifest, (system, 0, None))


def one_challenge_run_each(root: Path) -> None:
    """The hard questions are asked once: a second finished run would leave a choice."""
    found: dict[str, list[str]] = {}
    # By name, so that no record of another split is opened.
    for path in sorted(root.glob("runs/*-challenge_eval-*/manifest.json")):
        manifest = read_manifest(path.parent)
        if manifest.split == "challenge_eval":
            found.setdefault(manifest.arm.split(":")[0], []).append(path.parent.name)
    for system, runs in found.items():
        if len(runs) > 1:
            raise RoleError(f"{system} has more than one run on challenge_eval: {runs}")


def _as_listed(
    root: Path, c: Configuration, manifest: RunManifest, role: tuple[str, int, int | None]
) -> None:
    system, sample, first_cases = role
    arm = system if system == "closed_book" else f"{system}:{c.retriever}"
    listed = (c.system, c.sample, c.first_cases, c.model, c.prompts_hash, arm)
    ran = (system, sample, first_cases, manifest.model_ids[0], manifest.prompts_hash, manifest.arm)
    if listed != ran:
        raise RoleError(f"{manifest.run_id} is not what its role and listed configuration say")
    choices = load_choices(root)
    if choices is not None and c.embedder not in (
        None,
        choices.base_embedder,
        choices.tuned_embedder,
    ):
        raise RoleError(f"{manifest.run_id} used an embedder that {CHOICES_PATH} does not name")


def _expect(manifest: RunManifest, *, arm: str, split: str) -> None:
    if (manifest.arm, manifest.split) != (arm, split):
        raise RoleError(
            f"{manifest.run_id} is {manifest.arm} on {manifest.split}, listed as {arm} on {split}"
        )


def _position(role: str) -> int:
    return RETRIEVAL_ROLES.index(role) if role in RETRIEVAL_ROLES else len(RETRIEVAL_ROLES)

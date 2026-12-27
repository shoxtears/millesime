"""Records of runs, and the only way to the confirmatory question sets."""

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, JsonValue

from millesime.schema import BenchCase

_CHALLENGE_PREFIX = "challenge_"
_OPEN_SPLITS = ("dev", "calibration", "challenge_dev", "challenge_eval")
_CLOSED_SPLITS = ("test", "fiscalqa_masked")
# The first record of every dataset file carries our canary string under this id.
CANARY_ID = "_CANARY_"

Stratum = Literal["named", "never_named"]


class MaskedQuestion(BaseModel, frozen=True):
    """A FiscalQA question with its article references removed."""

    qid: str
    original_prompt: str
    masked_prompt: str
    stratum: Stratum
    article_cid: str
    version_id: str
    date: date


class TestSetClosed(Exception):
    __test__: ClassVar[bool] = False  # not a pytest class despite its name


class RunManifest(BaseModel, frozen=True):
    run_id: str
    created_at: datetime
    git_commit: str
    git_dirty: bool
    dataset_sha256: dict[str, str]
    arm: str
    model_ids: tuple[str, ...]
    prompts_hash: str
    seed: int
    split: str
    cost_nano_usd: int
    latency_p50_s: float
    latency_p95_s: float
    # Relative to the run directory.
    results_path: str = "items.jsonl"


def write_run(
    manifest: RunManifest, items: Sequence[Mapping[str, JsonValue]], *, root: Path = Path(".")
) -> Path:
    """Write `runs/<run_id>/`. An existing run is never overwritten."""
    directory = root / "runs" / manifest.run_id
    directory.mkdir(parents=True)
    lines = "".join(json.dumps(dict(item), ensure_ascii=False) + "\n" for item in items)
    (directory / manifest.results_path).write_text(lines)
    (directory / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    return directory


def split_path(root: Path, name: str) -> Path:
    """The file of a split: the challenge sets have a folder of their own, apart from the
    benchmark."""
    if name.startswith(_CHALLENGE_PREFIX):
        return root / "data" / "challenge" / f"{name.removeprefix(_CHALLENGE_PREFIX)}.jsonl"
    return root / "data" / "bench" / f"{name}.jsonl"


def load_split(name: str, *, root: Path = Path(".")) -> list[BenchCase]:
    if name in _CLOSED_SPLITS:
        raise TestSetClosed(f"{name!r} is read through open_test_set or open_masked_set only")
    if name not in _OPEN_SPLITS:
        raise ValueError(f"unknown split: {name!r}")
    return _parse(split_path(root, name).read_bytes(), BenchCase)


def open_test_set(reason: str, *, root: Path = Path(".")) -> list[BenchCase]:
    """Read the test split, after appending who-read-what to the access log."""
    return _parse(log_access(reason, "test", root=root), BenchCase)


def open_masked_set(reason: str, *, root: Path = Path(".")) -> list[MaskedQuestion]:
    """Read FiscalQA-masked, logged like the test split."""
    return _parse(log_access(reason, "fiscalqa_masked", root=root), MaskedQuestion)


def log_access(reason: str, name: str, *, root: Path = Path(".")) -> bytes:
    """Append an entry to `runs/test_access.log` and return the content it vouches for."""
    if name not in _CLOSED_SPLITS:
        raise ValueError(f"{name!r} is not a closed split")
    content = split_path(root, name).read_bytes()
    record_access(reason, name, content, root=root)
    return content


def record_access(
    reason: str, name: str, content: bytes | None = None, *, root: Path = Path(".")
) -> None:
    """The one writer of the access log. `content` is absent while a split is being made."""
    if not reason.strip():
        raise ValueError("opening a test set needs a reason")
    if name not in _CLOSED_SPLITS:
        raise ValueError(f"{name!r} is not a closed split")
    entry = {
        "time": datetime.now(UTC).isoformat(),
        "commit": _head_commit(root),
        "sha256": None if content is None else hashlib.sha256(content).hexdigest(),
        "name": name,
        "reason": reason,
    }
    log = root / "runs" / "test_access.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _parse[T: BaseModel](content: bytes, kind: type[T]) -> list[T]:
    # split, not splitlines: a prompt may contain U+2028.
    return [
        kind.model_validate_json(line)
        for line in content.split(b"\n")
        if line.strip() and json.loads(line).get("case_id") != CANARY_ID
    ]


def _head_commit(root: Path) -> str:
    command = ["git", "-C", str(root), "rev-parse", "HEAD"]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

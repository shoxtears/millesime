"""Records of runs, and the only way to the confirmatory question sets."""

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, JsonValue

from millesime.schema import BenchCase

_OPEN_SPLITS = ("dev", "calibration")
_CLOSED_SPLITS = ("test", "fiscalqa_masked")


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


def load_split(name: str, *, root: Path = Path(".")) -> list[BenchCase]:
    if name in _CLOSED_SPLITS:
        raise TestSetClosed(f"{name!r} is read through open_test_set(reason) only")
    if name not in _OPEN_SPLITS:
        raise ValueError(f"unknown split: {name!r}")
    return _parse(_split_path(root, name).read_bytes())


def open_test_set(reason: str, name: str = "test", *, root: Path = Path(".")) -> list[BenchCase]:
    """Read a confirmatory set, after appending who-read-what to `runs/test_access.log`."""
    if not reason.strip():
        raise ValueError("opening a test set needs a reason")
    if name not in _CLOSED_SPLITS:
        raise ValueError(f"{name!r} is not a closed split")
    content = _split_path(root, name).read_bytes()
    entry = {
        "time": datetime.now(UTC).isoformat(),
        "commit": _head_commit(root),
        "sha256": hashlib.sha256(content).hexdigest(),
        "name": name,
        "reason": reason,
    }
    log = root / "runs" / "test_access.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return _parse(content)


def _split_path(root: Path, name: str) -> Path:
    return root / "data" / "bench" / f"{name}.jsonl"


def _parse(content: bytes) -> list[BenchCase]:
    return [BenchCase.model_validate_json(line) for line in content.splitlines() if line.strip()]


def _head_commit(root: Path) -> str:
    command = ["git", "-C", str(root), "rev-parse", "HEAD"]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

"""What may run on a closed set, shared by every program that runs on one.

`data/confirmatory.json` lists the configurations, each program under a key of its own. A run
needs a reason, a committed tree and a listed configuration, and a configuration runs once.

A run that is let through is noted in `runs/test_starts.log`, which is to be committed with the
access log once the run is over: the finished run folder alone can be deleted, or be missing in
another worktree. An unfinished run may be started again, at the same commit only.
"""

import hashlib
import json
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, JsonValue, TypeAdapter

CONFIRMATORY_PATH = Path("data/confirmatory.json")
STARTS_PATH = Path("runs/test_starts.log")

_FILE = TypeAdapter(dict[str, list[JsonValue]])


class Refused(Exception):
    """A run on a closed set that the protocol does not allow. Nothing has been read."""


class _Start(BaseModel):
    run: str
    """The pattern of the run folder, which names the set and the configuration."""
    commit: str
    time: datetime


class RetrievalConfiguration(BaseModel, frozen=True):
    """One retrieval arm with the models it runs, listed under `retrieval`."""

    arm: str
    embedder: str | None
    """`EmbedderSpec.key`, so that other weights are another configuration."""
    reranker: str | None

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]


def listed(key: str, *, root: Path = Path(".")) -> list[JsonValue]:
    return _read(root).get(key, [])


def add_listed(key: str, entry: BaseModel, *, root: Path = Path(".")) -> bool:
    """False when it is listed already. The other keys of the file are kept.

    The file takes effect once it is committed.
    """
    content = _read(root)
    dumped = entry.model_dump(mode="json")
    if dumped in content.get(key, []):
        return False
    content[key] = [*content.get(key, []), dumped]
    path = root / CONFIRMATORY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n")
    return True


def require_permission(
    key: str,
    runs: Sequence[tuple[BaseModel, str]],
    reason: str | None,
    *,
    root: Path = Path("."),
) -> None:
    """Each run is an entry and the pattern its finished run folder would match.

    Raises `Refused` unless all of them may run now; then their start is noted.
    """
    if reason is None or not reason.strip():
        raise Refused("a closed split needs --reason")
    # `runs/` holds what runs write, the access log included.
    if _git(root, "status", "--porcelain", "--", ".", ":(exclude)runs"):
        raise Refused("the git tree has uncommitted changes")
    if not (root / CONFIRMATORY_PATH).is_file():
        raise Refused(f"{CONFIRMATORY_PATH} is missing: run --write-confirmatory and commit it")
    permitted = listed(key, root=root)
    head = _git(root, "rev-parse", "HEAD")
    starts = _starts(root)
    for entry, pattern in runs:
        if entry.model_dump(mode="json") not in permitted:
            raise Refused(
                f"this configuration is not listed in {CONFIRMATORY_PATH}: "
                f"{entry.model_dump_json()}"
            )
        # A run writes its manifest last, so an interrupted one may be replayed.
        finished = list(root.glob(f"runs/{pattern}/manifest.json"))
        if finished:
            raise Refused(f"this configuration has already run: {finished[0].parent}")
        elsewhere = [s.commit for s in starts if s.run == pattern and s.commit != head]
        if elsewhere:
            raise Refused(
                f"this configuration was started at commit {elsewhere[0][:12]} ({STARTS_PATH}) "
                "and may be resumed there only"
            )
    _note_starts(root, [pattern for _, pattern in runs], head)


def _starts(root: Path) -> list[_Start]:
    """From the working tree and from the commit, so that deleting `runs/` forgets nothing."""
    path = root / STARTS_PATH
    local = path.read_text(encoding="utf-8") if path.is_file() else ""
    # Fails when the file was never committed, which is the usual first run.
    command = ["git", "-C", str(root), "show", f"HEAD:./{STARTS_PATH.as_posix()}"]
    committed = subprocess.run(command, check=False, capture_output=True, text=True).stdout
    return [_Start.model_validate_json(line) for line in (local + committed).split("\n") if line]


def _note_starts(root: Path, patterns: Sequence[str], commit: str) -> None:
    path = root / STARTS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    with path.open("a", encoding="utf-8") as file:
        for pattern in patterns:
            file.write(_Start(run=pattern, commit=commit, time=now).model_dump_json() + "\n")


def _read(root: Path) -> dict[str, list[JsonValue]]:
    path = root / CONFIRMATORY_PATH
    return _FILE.validate_json(path.read_bytes()) if path.is_file() else {}


def _git(root: Path, *arguments: str) -> str:
    command = ["git", "-C", str(root), *arguments]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

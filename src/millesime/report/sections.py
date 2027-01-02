"""What `route` and `claims` share: the stored runs of sample 0, and a file that holds one
section per split. A closed split is replayed once; `--again` replays it on purpose."""

import json
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from millesime.agent.common import MODEL
from millesime.evals.runs import record_access
from millesime.report.figure import Figure
from millesime.report.gold import Gold, load_gold
from millesime.report.roles import (
    EXTRACT_PATH,
    BenchItem,
    RoleError,
    read_items,
    read_manifest,
    system_directories,
)


class Replay(BaseModel, frozen=True):
    runs: dict[str, str]
    figures: dict[str, Figure]
    """Keyed `<path or system>.<measure>`."""


class Earlier(BaseModel, frozen=True):
    """A replay of a closed split that a later one replaced."""

    commit: str
    reason: str | None = None


class Section(Replay, frozen=True):
    """One split of a section file."""

    commit: str
    reason: str | None = None
    earlier: tuple[Earlier, ...] = ()


def gold_of(split: str, root: Path) -> Gold:
    gold = load_gold(split, root)
    if gold is None:
        raise RoleError(f"there is no gold for {split}")
    return gold


def stored_items(
    root: Path, run_id: str, *, system: str, split: str, gold: Gold
) -> list[BenchItem]:
    """The items of a stored run, which ran on the gold as it is and holds every case once."""
    directory = system_directories(root, [run_id], system=system, split=split, model=MODEL)[0]
    if read_manifest(directory).dataset_sha256.get(f"{split}.jsonl") != gold.sha256:
        raise RoleError(f"{run_id} ran on other data than {split} holds now")
    items = read_items(directory, BenchItem)
    if sorted(i.case_id for i in items) != sorted(c.case_id for c in gold.cases):
        raise RoleError(f"{run_id} does not hold every case of {split} once")
    return items


def load_sections(root: Path, file: Path) -> dict[str, Section]:
    path = root / file
    if not path.is_file():
        return {}
    return TypeAdapter(dict[str, Section]).validate_json(path.read_bytes())


def section_figures(root: Path, file: Path, word: str) -> dict[str, Figure]:
    """The committed sections as `<word>.<split>.<key>`."""
    return {
        f"{word}.{split}.{key}": figure
        for split, section in load_sections(root, file).items()
        for key, figure in section.figures.items()
    }


def section_problems(
    root: Path, file: Path, replays: Mapping[str, Callable[[], Replay]]
) -> list[str]:
    """Each committed section replayed from the stored runs. Nothing goes to the access log."""
    problems: list[str] = []
    for name, section in load_sections(root, file).items():
        if name not in replays:
            problems.append(f"{file}: unknown split {name}")
            continue
        now = replays[name]()
        if (now.runs, now.figures) != (section.runs, section.figures):
            problems.append(f"{file}: the {name} section differs from what the runs give")
    return problems


def write_section(
    root: Path,
    file: Path,
    split: str,
    reason: str | None,
    *,
    closed: bool,
    again: bool,
    runs: Callable[[], object],
    replayed: Callable[[], Replay],
) -> Section:
    """Replay `split` and keep its section. A test replay is logged before anything is read.

    `runs` raises when a run is missing.
    """
    sections = load_sections(root, file)
    replaced: tuple[Earlier, ...] = ()
    if closed:
        if not (reason or "").strip():
            raise RoleError(f"{split} was already opened: give --reason")
        if (old := sections.get(split)) is not None:
            if not again:
                raise RoleError(
                    f"{file} holds {split} already: it is replayed once; "
                    "--again with --reason replaces it"
                )
            replaced = (*old.earlier, Earlier(commit=old.commit, reason=old.reason))
    if split == "test":
        # What is missing is found before an entry says that the set was read.
        runs()
        extract = root / EXTRACT_PATH
        if not extract.is_file():
            raise RoleError(f"there is no gold for {split}")
        record_access(reason or "", "test", extract.read_bytes(), root=root)
    found = replayed()
    section = Section(
        runs=found.runs,
        figures=found.figures,
        commit=_head(root),
        reason=reason if closed else None,
        earlier=replaced,
    )
    sections[split] = section
    path = root / file
    path.parent.mkdir(parents=True, exist_ok=True)
    dumped = {name: s.model_dump(mode="json") for name, s in sections.items()}
    for entry in dumped.values():
        if not entry["earlier"]:
            del entry["earlier"]
    path.write_text(json.dumps(dumped, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return section


def _head(root: Path) -> str:
    command = ["git", "-C", str(root), "rev-parse", "HEAD"]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

"""Gold of a split.

Dev and calibration are read directly. The test split is read once through `open_test_set`,
after the confirmatory runs, and kept without any question wording in `reports/gold_test.jsonl`:
a report that opened the set each time would change the access count it prints.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from millesime.evals.runs import load_split, open_test_set
from millesime.report.roles import load_roles
from millesime.schema import BenchCase

EXTRACT_PATH = Path("reports/gold_test.jsonl")
_NOTES = frozenset({"change_kind", "refusal_kind", "wording", "date_kind", "clean"})


@dataclass(frozen=True)
class Gold:
    cases: list[BenchCase]
    sha256: str
    """Of the dataset file the cases come from, to compare with what a run recorded."""


def load_gold(split: str, root: Path) -> Gold | None:
    """None when the split does not exist yet, or the test extract was not made."""
    if split == "test":
        path = root / EXTRACT_PATH
        if not path.is_file():
            return None
        header, *lines = [line for line in path.read_bytes().split(b"\n") if line]
        cases = [BenchCase.model_validate_json(line) for line in lines]
        return Gold(cases, json.loads(header)["source_sha256"])
    path = root / "data" / "bench" / f"{split}.jsonl"
    if not path.is_file():
        return None
    return Gold(load_split(split, root=root), hashlib.sha256(path.read_bytes()).hexdigest())


def extract_test_gold(reason: str, *, root: Path = Path(".")) -> Path:
    if not load_roles(root).systems.get("test"):
        raise ValueError("no test run is listed yet: the confirmatory run is not over")
    cases = open_test_set(reason, root=root)
    source = root / "data" / "bench" / "test.jsonl"
    lines = [json.dumps({"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})]
    lines += [_wordless(case).model_dump_json() for case in cases]
    path = root / EXTRACT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines))
    return path


def _wordless(case: BenchCase) -> BenchCase:
    return case.model_copy(
        update={
            "questions": tuple(q.model_copy(update={"prompt": ""}) for q in case.questions),
            "notes": {k: v for k, v in case.notes.items() if k in _NOTES},
        }
    )

"""The demo's example: the amount in the law at each date, and what each side answered.

The amount comes from `demo/example_law.json`, read in the store by hand and checked here against
it, never from an answer of one of the systems compared.
"""

from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

from millesime.demo.recordings import load_recordings
from millesime.quantities import Quantity, find_quantities, normalise, parse_quantity, same_quantity
from millesime.report.corpus import Corpus
from millesime.report.roles import RoleError
from millesime.schema import Answer

RECORDINGS_PATH = Path("demo/recorded.json")
LAW_PATH = Path("demo/example_law.json")
_GROUP = "farm-deficits"
_NONE = {"refuse": "no answer (declined)", "ask": "no answer (asked back)"}


class ExampleRow(BaseModel, frozen=True):
    on: str
    law: str
    ordinary: str
    millesime: str


class _Stated(BaseModel):
    """What the law says on one date, and the words that say it."""

    model_config = ConfigDict(extra="forbid")

    date: date
    version_id: str
    value: str
    unit: str
    quote: str


def example_rows(root: Path, corpus: Corpus) -> tuple[ExampleRow, ...]:
    """A row for each date of the law file; none while nothing of the group is recorded."""
    path = root / LAW_PATH
    stated: list[_Stated] = []
    if path.is_file():
        stated = TypeAdapter(dict[str, list[_Stated]]).validate_json(path.read_bytes())[_GROUP]
    amounts = {entry.date.isoformat(): (entry, _checked(entry, corpus)) for entry in stated}
    recorded = {
        e.id.removeprefix(f"{_GROUP}@"): e
        for e in load_recordings(root / RECORDINGS_PATH).entries
        if e.id.startswith(f"{_GROUP}@")
    }
    if not recorded:
        return ()
    if unstated := sorted(set(recorded) - set(amounts)):
        raise RoleError(f"{LAW_PATH} states no amount for the recorded dates {unstated}")
    rows: list[ExampleRow] = []
    for on, (entry, amount) in sorted(amounts.items()):
        found = recorded.get(on)
        ordinary = millesime = "not recorded"
        if found is not None:
            ordinary = _said(found.current_text.answer, amount)
            millesime = _said(found.shipped.answer, amount)
        law = f"{entry.value} {entry.unit}"
        rows.append(ExampleRow(on=on, law=law, ordinary=ordinary, millesime=millesime))
    return tuple(rows)


def _checked(entry: _Stated, corpus: Corpus) -> Quantity:
    """The amount, once the store agrees with the entry; anything else stops the build."""
    wrong = f"{LAW_PATH}, {entry.date}:"
    cited = corpus.version(entry.version_id)
    current = None if cited is None else corpus.in_force(cited.cid, entry.date)
    if current is None or current.version_id != entry.version_id:
        raise RoleError(f"{wrong} {entry.version_id} is not the version in force on that date")
    quote = normalise(entry.quote)
    if not quote or quote not in normalise(current.text):
        raise RoleError(f"{wrong} the quote is not in the text of {entry.version_id}")
    amount = parse_quantity(entry.value, entry.unit)
    if amount is None or not any(same_quantity(q, amount) for q in find_quantities(quote)):
        raise RoleError(f"{wrong} the quote does not hold {entry.value} {entry.unit}")
    return amount


def _said(answer: Answer | None, law: Quantity) -> str:
    """A wrong or missing amount is said in words, so that no reader has to compare numbers."""
    if answer is None or answer.action != "answer":
        return "no answer" if answer is None else _NONE[answer.action]
    shown = " and ".join(dict.fromkeys(f"{c.value} {c.unit}" for c in answer.claims))
    stated = (parse_quantity(c.value, c.unit) for c in answer.claims)
    if any(q is not None and same_quantity(q, law) for q in stated):
        return shown
    return f"wrong: {shown}"

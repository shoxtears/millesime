"""The check of the judge (PREREG section 3): agreement with labels made without its verdicts.

`python -m millesime.evals.judge_check sheet --runs runs/<id> ...` draws claims of dev runs into
a sheet to label. The sheet holds what the judge sees and nothing else; the stratum and the
source of each row go to `<sheet>.key.json`, which is not to be read while labelling.

`... score --labels <file> --labelled-by "<who>"` asks the judge about the same claims and writes
`reports/judge.json` and `data/judge_labels.jsonl`. Replies the evaluation stored are reused;
`--dry-run` says what the rest would cost and `--live` pays for them.
"""

import argparse
import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import psycopg
from pydantic import BaseModel, JsonValue, StrictBool, ValidationError

from millesime.agent.evaluate import Timelines, version_facts
from millesime.config import Settings
from millesime.evals.cases import Condition, JudgeItem, ReasonCode, claims_to_judge
from millesime.evals.judge import (
    JUDGE_MODEL,
    JUDGE_PROMPT_VERSION,
    SYSTEM,
    Verdict,
    judge,
    judge_request,
    user_prompt,
)
from millesime.evals.runs import load_split
from millesime.llm import (
    LLM,
    RecordingMissing,
    RecordStore,
    SpendLedger,
    Transport,
    cost_nanousd,
    worst_case_input_tokens,
)
from millesime.quantities import parse_quantity, same_quantity
from millesime.report.roles import BenchItem, is_judged, read_items, read_manifest
from millesime.schema import BenchCase
from millesime.store.query import Store

SHEET_PATH = Path(".local/judge/sheet.jsonl")
LABELS_PATH = Path("data/judge_labels.jsonl")
REPORT_PATH = Path("reports/judge.json")
SEED = 20260805
_SIZE = 60
_JUDGE_REASONS = frozenset(
    {ReasonCode.CONDITION_CONTRADICTS, ReasonCode.CONDITION_MISSING, ReasonCode.UNSUPPORTED}
)
# The judge asks again, under another sample number, for a reply it cannot read.
_REPLIES_PER_ITEM = 2

Stratum = Literal["hard", "other"]


class Source(BaseModel, frozen=True):
    run: str
    case_id: str
    question_id: str
    claim_index: int


class Entry(BaseModel, frozen=True):
    """One row of the key: what the sheet must not say about a row."""

    id: str
    stratum: Stratum
    item: JudgeItem
    sources: tuple[Source, ...]


class Key(BaseModel, frozen=True):
    seed: int
    items: tuple[Entry, ...]


class Label(BaseModel, frozen=True):
    id: str
    condition: Condition
    supported: StrictBool
    note: str = ""


class Judged(BaseModel, frozen=True):
    condition: Condition
    supported: bool
    readable: bool
    reason: str


class LabelledItem(BaseModel, frozen=True):
    """A row of `data/judge_labels.jsonl`; the text of the version is left out."""

    id: str
    claim: dict[str, JsonValue]
    label: Label
    verdict: Judged
    judge_prompt_version: str


class Agreement(BaseModel, frozen=True):
    """`cohen_kappa` is None when both sides use one single class: chance agreement is then 1."""

    agreed: int
    cohen_kappa: float | None


class JudgeReport(BaseModel, frozen=True):
    """`agreed` and `cohen_kappa` are over the pair (condition, supported)."""

    labelled: int
    agreed: int
    cohen_kappa: float | None
    labelled_by: str
    condition: Agreement
    supported: Agreement
    passes: Agreement
    """Whether the claim passes: supported and consistent, which the score asks of a gold fact."""
    judge_model: str
    judge_prompt_version: str
    seed: int
    unreadable: int
    disagreements: tuple[str, ...]


def agreement(pairs: Sequence[tuple[object, object]]) -> Agreement:
    """Raw agreement and Cohen's kappa of (label, verdict) pairs."""
    total = len(pairs)
    agreed = sum(label == verdict for label, verdict in pairs)
    labels = [label for label, _ in pairs]
    verdicts = [verdict for _, verdict in pairs]
    # Chance agreement times total squared, kept whole so that "it is 1" is exact.
    chance = sum(labels.count(k) * verdicts.count(k) for k in set(labels))
    if chance == total * total:
        return Agreement(agreed=agreed, cohen_kappa=None)
    kappa = (agreed * total - chance) / (total * total - chance)
    return Agreement(agreed=agreed, cohen_kappa=kappa)


def item_id(item: JudgeItem) -> str:
    """Two items the judge cannot tell apart have one id."""
    return hashlib.sha256(user_prompt(item).encode()).hexdigest()[:12]


def candidates(
    runs: Sequence[Path], cases: Sequence[BenchCase], store: Timelines, *, dataset_sha256: str
) -> list[Entry]:
    """The claims the judge was asked about in these runs, one entry for each distinct prompt."""
    by_id = {case.case_id: case for case in cases}
    found: dict[str, Entry] = {}
    for directory in runs:
        manifest = read_manifest(directory)
        if manifest.split != "dev":
            raise SystemExit(f"{directory.name} is a run on {manifest.split}: dev runs only")
        if manifest.dataset_sha256.get("dev.jsonl") != dataset_sha256:
            raise SystemExit(f"{directory.name}: dev changed since the run")
        if not is_judged(directory):
            raise SystemExit(f"{directory.name} was not judged: it has no failures to draw from")
        for stored in read_items(directory, BenchItem):
            case = by_id[stored.case_id]
            failed = any(
                r.code in _JUDGE_REASONS for q in stored.score.questions for r in q.reasons
            )
            cited = [p.version_id for q in case.questions for p in q.propositions]
            cited += [
                c.version_id for o in stored.outcomes.values() if o.answer for c in o.answer.claims
            ]
            facts = version_facts(store, cited)
            for question in case.questions:
                answer = stored.outcomes[question.question_id].answer
                if answer is None:
                    continue
                for item in claims_to_judge(answer, question, facts):
                    identity = item_id(item)
                    source = Source(
                        run=directory.name,
                        case_id=case.case_id,
                        question_id=item.question_id,
                        claim_index=item.claim_index,
                    )
                    known = found.get(identity)
                    hard = failed or _differs(item) or (known and known.stratum == "hard")
                    found[identity] = Entry(
                        id=identity,
                        stratum="hard" if hard else "other",
                        item=known.item if known else item,
                        sources=(*known.sources, source) if known else (source,),
                    )
    return list(found.values())


def draw(entries: Sequence[Entry], size: int, seed: int) -> list[Entry]:
    """Up to half from the hard stratum, the rest from the other; a short one is filled up."""
    if len(entries) < size:
        raise SystemExit(f"{size} items asked for, only {len(entries)} to draw from")
    chooser = random.Random(seed)
    ordered = sorted(entries, key=lambda entry: entry.id)
    hard = [entry for entry in ordered if entry.stratum == "hard"]
    other = [entry for entry in ordered if entry.stratum == "other"]
    from_hard = max(min(size // 2, len(hard)), size - len(other))
    drawn = chooser.sample(hard, from_hard) + chooser.sample(other, size - from_hard)
    # So that the position of a row says nothing about its stratum.
    chooser.shuffle(drawn)
    return drawn


def sheet_row(entry: Entry) -> dict[str, JsonValue]:
    """Cut out of the judge's own prompt, so the sheet cannot show more or less than it does."""
    claim, facts, text = user_prompt(entry.item).split("\n\n", 2)
    return {
        "id": entry.id,
        "claim": json.loads(claim.removeprefix("Affirmation : ")),
        "facts": json.loads(facts.removeprefix("Faits de référence : ")),
        "text": text.removeprefix("Texte de la version :\n<texte>\n").removesuffix("\n</texte>"),
        "condition": "",
        "supported": "",
        "note": "",
    }


def read_labels(path: Path, key: Key) -> list[Label]:
    """One label for each row of the sheet, in the order of the sheet."""
    wanted = {entry.id for entry in key.items}
    found: dict[str, Label] = {}
    # split, not splitlines: a text may contain U+2028.
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            label = Label.model_validate_json(line)
        except ValidationError as error:
            fields = ", ".join(".".join(map(str, e["loc"])) for e in error.errors())
            raise SystemExit(
                f"{path}, line {number}: not a label ({fields}). condition is consistent, "
                "missing or contradicts; supported is true or false"
            ) from None
        if label.id not in wanted:
            raise SystemExit(f"{path}, line {number}: unknown id {label.id}")
        if label.id in found:
            raise SystemExit(f"{path}, line {number}: id {label.id} is labelled twice")
        found[label.id] = label
    if missing := [entry.id for entry in key.items if entry.id not in found]:
        raise SystemExit(f"{path}: missing {len(missing)} label(s): {', '.join(missing)}")
    return [found[entry.id] for entry in key.items]


def compare(
    labels: Sequence[Label], verdicts: Sequence[Verdict], *, labelled_by: str, seed: int
) -> JudgeReport:
    judged = [verdict.judgement for verdict in verdicts]
    both = list(zip(labels, judged, strict=True))
    pair = agreement([((a.condition, a.supported), (b.condition, b.supported)) for a, b in both])
    return JudgeReport(
        labelled=len(both),
        agreed=pair.agreed,
        cohen_kappa=pair.cohen_kappa,
        labelled_by=labelled_by,
        condition=agreement([(a.condition, b.condition) for a, b in both]),
        supported=agreement([(a.supported, b.supported) for a, b in both]),
        passes=agreement(
            [
                (
                    a.supported and a.condition == "consistent",
                    b.supported and b.condition == "consistent",
                )
                for a, b in both
            ]
        ),
        judge_model=JUDGE_MODEL,
        judge_prompt_version=JUDGE_PROMPT_VERSION,
        seed=seed,
        unreadable=sum(not verdict.readable for verdict in verdicts),
        disagreements=tuple(
            a.id for a, b in both if (a.condition, a.supported) != (b.condition, b.supported)
        ),
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    root: Path = Path("."),
    store: Timelines | None = None,
    transport: Transport | None = None,
) -> None:
    arguments = _parse_arguments(argv)
    if arguments.command == "sheet":
        _sheet(arguments, root, store)
    else:
        _score(arguments, root, transport)


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("sheet", help="draw claims of dev runs into a sheet to label")
    sheet.add_argument("--runs", nargs="+", required=True, type=Path)
    sheet.add_argument("--size", type=int, default=_SIZE)
    sheet.add_argument("--seed", type=int, default=SEED)
    sheet.add_argument("--out", type=Path, default=SHEET_PATH)
    sheet.add_argument("--exclude", type=Path, help="labelled items whose claims are not drawn")
    score = commands.add_parser("score", help="compare the judge with the labels")
    score.add_argument("--labels", required=True, type=Path)
    score.add_argument("--labelled-by", required=True, help="printed by the report as it is")
    score.add_argument("--sheet", type=Path, default=SHEET_PATH, help="the sheet that was labelled")
    paid = score.add_mutually_exclusive_group()
    paid.add_argument("--dry-run", action="store_true", help="count the new calls, send nothing")
    paid.add_argument("--live", action="store_true", help="pay for the replies not stored yet")
    return parser.parse_args(argv)


def _sheet(arguments: argparse.Namespace, root: Path, store: Timelines | None) -> None:
    runs: list[Path] = arguments.runs
    exclude: Path | None = arguments.exclude
    out: Path = root / arguments.out
    cases = load_split("dev", root=root)
    content = (root / "data/bench/dev.jsonl").read_bytes()
    if store is None:
        store = Store(psycopg.connect(Settings.load().database_url, autocommit=True))
    entries = candidates(
        [root / run for run in runs],
        cases,
        store,
        dataset_sha256=hashlib.sha256(content).hexdigest(),
    )
    if exclude is not None:
        seen = [item.claim for item in _labelled(root / exclude)]
        entries = [e for e in entries if sheet_row(e)["claim"] not in seen]
    drawn = draw(entries, arguments.size, arguments.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(sheet_row(e), ensure_ascii=False) + "\n" for e in drawn),
        encoding="utf-8",
    )
    key_path = _key_path(out)
    key_path.write_text(Key(seed=arguments.seed, items=tuple(drawn)).model_dump_json() + "\n")
    print(
        f"{len(drawn)} items in {out}. The sheet holds no verdict of the judge, no stratum, no "
        f"run and no system; those are in {key_path}, not to be opened before labelling ends.\n"
        "Fill condition (consistent, missing, contradicts), supported (true, false) and, if "
        f"wanted, note. The rules are the judge's own instructions:\n\n{SYSTEM}"
    )


def _score(arguments: argparse.Namespace, root: Path, transport: Transport | None) -> None:
    labelled_by: str = arguments.labelled_by.strip()
    if not labelled_by:
        raise SystemExit("--labelled-by is empty: say who or what made the labels")
    key = Key.model_validate_json(_key_path(root / arguments.sheet).read_bytes())
    if any(item_id(entry.item) != entry.id for entry in key.items):
        raise SystemExit("the judge's prompt changed since the sheet was drawn: draw a new one")
    labels = read_labels(root / arguments.labels, key)

    settings = Settings.load()
    records = RecordStore(settings.local_dir / "records.sqlite", settings.recordings_dir)
    items = [entry.item for entry in key.items]
    requests = [judge_request(item) for item in items]
    new = [request for request in requests if records.get(request.key()) is None]
    highest = _REPLIES_PER_ITEM * sum(
        cost_nanousd(r.model, worst_case_input_tokens(r), r.max_tokens, batch=True) for r in new
    )
    cost = (
        f"{len(new)} new calls, at most {highest / 1e9:.3f} USD "
        "(a reply that cannot be read is asked for once more)"
    )
    if arguments.dry_run:
        print(cost)
        return
    if arguments.live:
        ledger = SpendLedger(settings.local_dir / "spend.sqlite")
        llm = LLM(mode="live", ledger=ledger, records=records, transport=transport)
    else:
        llm = LLM(mode="replay", ledger=None, records=records)
    try:
        verdicts = judge(items, llm)
    except RecordingMissing:
        raise SystemExit(f"{cost}. Pass --live to pay for them") from None

    report = compare(labels, verdicts, labelled_by=labelled_by, seed=key.seed)
    _write(root, report, key, labels, verdicts)
    print(_summary(report))
    # Raw agreement below 90%, in whole numbers.
    if report.agreed * 10 < report.labelled * 9:
        raise SystemExit(
            f"raw agreement {report.agreed}/{report.labelled} is below 90%. The protocol: "
            '"change the prompt on dev, check on 60 new answers" (section 3). Draw them with '
            f"`sheet --exclude {LABELS_PATH}`."
        )


def _write(
    root: Path,
    report: JudgeReport,
    key: Key,
    labels: Sequence[Label],
    verdicts: Sequence[Verdict],
) -> None:
    # Rows of earlier rounds stay: they are published too, and `--exclude` must know them.
    rows = {row.id: row for row in _labelled(root / LABELS_PATH)}
    for entry, label, verdict in zip(key.items, labels, verdicts, strict=True):
        rows[entry.id] = LabelledItem(
            id=entry.id,
            claim=entry.item.claim.model_dump(mode="json", exclude={"version_id"}),
            label=label,
            verdict=Judged(
                condition=verdict.judgement.condition,
                supported=verdict.judgement.supported,
                readable=verdict.readable,
                reason=verdict.reason,
            ),
            judge_prompt_version=report.judge_prompt_version,
        )
    (root / LABELS_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / LABELS_PATH).write_text(
        "".join(
            json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n"
            for row in rows.values()
        ),
        encoding="utf-8",
    )
    (root / REPORT_PATH).parent.mkdir(parents=True, exist_ok=True)
    dumped = report.model_dump(mode="json")
    (root / REPORT_PATH).write_text(
        json.dumps(dumped, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _summary(report: JudgeReport) -> str:
    lines = [f"labels by {report.labelled_by}; {report.unreadable} unreadable verdict(s)"]
    for name, found in (
        (
            "condition and supported",
            Agreement(agreed=report.agreed, cohen_kappa=report.cohen_kappa),
        ),
        ("condition", report.condition),
        ("supported", report.supported),
        ("claim passes", report.passes),
    ):
        kappa = "undefined" if found.cohen_kappa is None else f"{found.cohen_kappa:.2f}"
        lines.append(f"{name}: {found.agreed}/{report.labelled} agreed, kappa {kappa}")
    return "\n".join(lines)


def _labelled(path: Path) -> list[LabelledItem]:
    if not path.is_file():
        return []
    lines = path.read_bytes().split(b"\n")
    return [LabelledItem.model_validate_json(line) for line in lines if line]


def _key_path(sheet: Path) -> Path:
    return sheet.with_name(f"{sheet.stem}.key.json")


def _differs(item: JudgeItem) -> bool:
    """No gold fact of the cited version states this amount."""
    stated = parse_quantity(item.claim.value, item.claim.unit)
    for proposition in item.propositions:
        gold = parse_quantity(proposition.value, proposition.unit)
        if stated is not None and gold is not None and same_quantity(stated, gold):
            return False
    return True


if __name__ == "__main__":
    main()

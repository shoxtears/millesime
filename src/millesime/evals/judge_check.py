"""The check of the judge (PREREG section 3): agreement with labels made without its verdicts.

`python -m millesime.evals.judge_check sheet --runs runs/<id> ...` draws claims of dev runs into
a sheet to label. The sheet holds what the judge sees and nothing else; the stratum and the
source of each row go to `<sheet>.key.json`, which is not to be read while labelling.

`... score --labels <file> --labelled-by "<who>"` asks the judge about the same claims and writes
`reports/judge.json` and `data/judge_labels.jsonl`. The pair of options may be given twice, for
two sets of labels. Replies the evaluation stored are reused; `--dry-run` says what the rest would
cost and `--live` pays for them.

Where nearly every claim passes, agreement cannot tell the judge from one that always says yes.
`... list --runs ...` writes the claims left outside the sheet, without verdicts, and
`... altered --claims <file> --runs ...` asks the judge about rows that were made wrong on
purpose from them.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import psycopg
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    TypeAdapter,
    ValidationError,
)

from millesime.agent.evaluate import Timelines, version_facts
from millesime.config import Settings
from millesime.evals.cases import (
    ClaimJudgement,
    Condition,
    JudgeItem,
    ReasonCode,
    claims_to_judge,
)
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
from millesime.quantities import normalise, parse_quantity, same_quantity
from millesime.report.roles import BenchItem, is_judged, read_items, read_manifest
from millesime.schema import BenchCase
from millesime.store.query import Store

SHEET_PATH = Path(".local/judge/sheet.jsonl")
LABELS_PATH = Path("data/judge_labels.jsonl")
REPORT_PATH = Path("reports/judge.json")
ALTERED_PATH = Path("data/judge_altered.jsonl")
POOL_PATH = Path(".local/judge/pool.jsonl")
SEED = 20260805
_SIZE = 60
_JUDGE_REASONS = frozenset(
    {ReasonCode.CONDITION_CONTRADICTS, ReasonCode.CONDITION_MISSING, ReasonCode.UNSUPPORTED}
)
# The judge asks again, under another sample number, for a reply it cannot read.
_REPLIES_PER_ITEM = 2

Stratum = Literal["hard", "other"]
_Pair = tuple[Condition, bool]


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
    skipped_cases: tuple[str, ...] = ()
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


class Given(BaseModel, frozen=True):
    """What one labeller said of a claim."""

    labelled_by: str
    condition: Condition
    supported: bool
    note: str


class LabelledItem(BaseModel, frozen=True):
    """A row of `data/judge_labels.jsonl`; the text of the version is left out."""

    id: str
    claim: dict[str, JsonValue]
    labels: tuple[Given, ...]
    verdict: Judged
    judge_prompt_version: str


class Agreement(BaseModel, frozen=True):
    """`cohen_kappa` is None when both sides use one single class: chance agreement is then 1."""

    agreed: int
    cohen_kappa: float | None


class Comparison(Agreement, frozen=True):
    """Two judgements of each claim. `agreed` and `cohen_kappa` are over the pair
    (condition, supported)."""

    condition: Agreement
    supported: Agreement
    passes: Agreement
    """Whether the claim passes: supported and consistent, which the score asks of a gold fact."""
    disagreements: tuple[str, ...]


class Labeller(Comparison, frozen=True):
    """One set of labels against the judge."""

    labelled_by: str
    largest_class: int
    """Claims in the most frequent (condition, supported) class of these labels. Near all of
    them, kappa says nothing."""


class Skipped(BaseModel, frozen=True):
    count: int
    ids: tuple[str, ...]


class AgreementReport(BaseModel, frozen=True):
    """The part of `reports/judge.json` that `score` writes."""

    labelled: int
    cases: int
    """Dev cases the sampled claims come from."""
    rejected: int
    """Sampled claims that a labeller does not pass: the errors the judge could have missed."""
    labellers: tuple[Labeller, ...]
    """The 90% rule of the protocol applies to the first; a second one is reported only."""
    between_labellers: Comparison | None
    judge_model: str
    judge_prompt_version: str
    seed: int
    unreadable: int
    skipped_cases: Skipped
    hard_entries: int
    """Claims of the sample from the hard stratum."""


class Alteration(BaseModel, frozen=True):
    """A row of the claims file: a real claim with its subject or condition made wrong."""

    model_config = ConfigDict(extra="forbid")

    source: str
    subject: str
    condition: str
    changed: str = Field(min_length=1)
    """What was made wrong."""


class Missed(BaseModel, frozen=True):
    id: str
    changed: str


class AlteredReport(BaseModel, frozen=True):
    """`altered` in `reports/judge.json`. A claim is caught when the judge does not pass it; an
    unreadable verdict is not counted as a catch, although the score would count it against."""

    n: int
    caught: int
    missed: tuple[Missed, ...]
    unreadable: int
    judge_model: str
    judge_prompt_version: str
    written_by: str
    """Free text: who or what wrote the altered claims."""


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


def compare(ids: Sequence[str], first: Sequence[_Pair], second: Sequence[_Pair]) -> Comparison:
    """`first` and `second` hold (condition, supported) for the claims in `ids`."""
    both = list(zip(first, second, strict=True))
    pair = agreement(both)
    return Comparison(
        agreed=pair.agreed,
        cohen_kappa=pair.cohen_kappa,
        condition=agreement([(a[0], b[0]) for a, b in both]),
        supported=agreement([(a[1], b[1]) for a, b in both]),
        passes=agreement([(_passes(a), _passes(b)) for a, b in both]),
        disagreements=tuple(i for i, (a, b) in zip(ids, both, strict=True) if a != b),
    )


def alter(rows: Sequence[Alteration], entries: Sequence[Entry], sheet: Key) -> list[JudgeItem]:
    """The source items with their subject and condition replaced; the rest stays."""
    known = {entry.id: entry for entry in entries}
    drawn = {entry.id for entry in sheet.items}
    items: dict[str, JudgeItem] = {}
    for number, row in enumerate(rows, start=1):
        where = f"altered claim {number} ({row.source})"
        if row.source in drawn:
            raise SystemExit(f"{where}: its source is in the sheet")
        if row.source not in known:
            raise SystemExit(f"{where}: unknown source")
        item = known[row.source].item
        claim = item.claim
        if (normalise(row.subject).strip(), normalise(row.condition).strip()) == (
            normalise(claim.subject).strip(),
            normalise(claim.condition).strip(),
        ):
            raise SystemExit(f"{where}: changes nothing")
        replaced = {"subject": row.subject, "condition": row.condition}
        altered = item.model_copy(update={"claim": claim.model_copy(update=replaced)})
        if item_id(altered) in items:
            raise SystemExit(f"{where}: same as an earlier row")
        items[item_id(altered)] = altered
    return list(items.values())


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
    elif arguments.command == "list":
        _list(arguments, root, store)
    elif arguments.command == "altered":
        _altered(arguments, root, store, transport)
    else:
        _score(arguments, root, transport)


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("sheet", help="draw claims of dev runs into a sheet to label")
    sheet.add_argument("--size", type=int, default=_SIZE)
    sheet.add_argument("--seed", type=int, default=SEED)
    sheet.add_argument("--out", type=Path, default=SHEET_PATH)
    sheet.add_argument("--exclude", type=Path, help="labelled items whose claims are not drawn")
    sheet.add_argument(
        "--skip-cases", nargs="+", default=[], help="cases whose verdicts were already seen"
    )
    score = commands.add_parser("score", help="compare the judge with the labels")
    score.add_argument("--labels", required=True, type=Path, action="append")
    score.add_argument(
        "--labelled-by", required=True, action="append", help="printed by the report as it is"
    )
    pool = commands.add_parser("list", help="write the claims outside the sheet, to alter")
    pool.add_argument("--out", type=Path, default=POOL_PATH)
    altered = commands.add_parser("altered", help="ask the judge about claims made wrong")
    altered.add_argument("--claims", required=True, type=Path)
    altered.add_argument("--written-by", help="who or what wrote the claims; printed as it is")
    for command in (sheet, pool, altered):
        command.add_argument("--runs", nargs="+", required=True, type=Path)
    for command in (score, pool, altered):
        command.add_argument("--sheet", type=Path, default=SHEET_PATH, help="the sheet drawn")
    for command in (score, altered):
        paid = command.add_mutually_exclusive_group()
        paid.add_argument(
            "--dry-run", action="store_true", help="count the new calls, send nothing"
        )
        paid.add_argument("--live", action="store_true", help="pay for the replies not stored yet")
    return parser.parse_args(argv)


def _candidates(
    arguments: argparse.Namespace, root: Path, store: Timelines | None
) -> tuple[list[BenchCase], list[Entry]]:
    runs: list[Path] = arguments.runs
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
    return cases, entries


def _sheet(arguments: argparse.Namespace, root: Path, store: Timelines | None) -> None:
    exclude: Path | None = arguments.exclude
    skipped = sorted(set[str](arguments.skip_cases))
    out: Path = root / arguments.out
    cases, entries = _candidates(arguments, root, store)
    # A mistyped id would draw the claims it was meant to keep out.
    if unknown := set(skipped) - {case.case_id for case in cases}:
        raise SystemExit(f"--skip-cases: not in dev: {', '.join(sorted(unknown))}")
    entries = [entry for entry in entries if not _from_cases(entry, skipped)]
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
    key = Key(seed=arguments.seed, skipped_cases=tuple(skipped), items=tuple(drawn))
    key_path.write_text(key.model_dump_json() + "\n")
    print(
        f"{len(drawn)} items in {out}. The sheet holds no verdict of the judge, no stratum, no "
        f"run and no system; those are in {key_path}, not to be opened before labelling ends.\n"
        "Fill condition (consistent, missing, contradicts), supported (true, false) and, if "
        f"wanted, note. The rules are the judge's own instructions:\n\n{SYSTEM}"
    )


def _list(arguments: argparse.Namespace, root: Path, store: Timelines | None) -> None:
    sheet = _sheet_key(root / arguments.sheet)
    drawn = {entry.id for entry in sheet.items}
    _, entries = _candidates(arguments, root, store)
    left = [
        sheet_row(entry)
        for entry in sorted(entries, key=lambda entry: entry.id)
        if entry.id not in drawn and not _from_cases(entry, sheet.skipped_cases)
    ]
    out: Path = root / arguments.out
    out.parent.mkdir(parents=True, exist_ok=True)
    blank = ("condition", "supported", "note")
    out.write_text(
        "".join(
            json.dumps({k: v for k, v in row.items() if k not in blank}, ensure_ascii=False) + "\n"
            for row in left
        ),
        encoding="utf-8",
    )
    print(f"{len(left)} claims outside the sheet in {out}, without verdicts")


def _altered(
    arguments: argparse.Namespace,
    root: Path,
    store: Timelines | None,
    transport: Transport | None,
) -> None:
    written_by = (arguments.written_by or "").strip()
    if not written_by and not arguments.dry_run:
        raise SystemExit("--written-by is missing: say who or what wrote the altered claims")
    claims: Path = root / arguments.claims
    rows = _read_alterations(claims)
    sheet = _sheet_key(root / arguments.sheet)
    _, entries = _candidates(arguments, root, store)
    items = alter(rows, entries, sheet)
    verdicts = _ask(items, arguments, transport)
    if verdicts is None:
        return
    missed: list[Missed] = []
    caught = 0
    for row, verdict in zip(rows, verdicts, strict=True):
        if verdict.readable and not _passes(_pair(verdict.judgement)):
            caught += 1
        else:
            missed.append(Missed(id=row.source, changed=row.changed))
    report = AlteredReport(
        n=len(rows),
        caught=caught,
        missed=tuple(missed),
        unreadable=sum(not verdict.readable for verdict in verdicts),
        judge_model=JUDGE_MODEL,
        judge_prompt_version=JUDGE_PROMPT_VERSION,
        written_by=written_by,
    )
    # The report names this file, so the command that counts the claims publishes them.
    (root / ALTERED_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / ALTERED_PATH).write_bytes(claims.read_bytes())
    _merge(root, {"altered": report.model_dump(mode="json")})
    print(f"caught {report.caught} of {report.n}; {report.unreadable} unreadable verdict(s)")
    for miss in report.missed:
        print(f"missed {miss.id}: {miss.changed}")


def _score(arguments: argparse.Namespace, root: Path, transport: Transport | None) -> None:
    paths: list[Path] = arguments.labels
    names = [name.strip() for name in list[str](arguments.labelled_by)]
    if len(paths) != len(names) or len(paths) > 2:
        raise SystemExit("--labels and --labelled-by go in pairs, one or two of them")
    if not all(names):
        raise SystemExit("--labelled-by is empty: say who or what made the labels")
    key = _sheet_key(root / arguments.sheet)
    if any(item_id(entry.item) != entry.id for entry in key.items):
        raise SystemExit("the judge's prompt changed since the sheet was drawn: draw a new one")
    given = [read_labels(root / path, key) for path in paths]

    verdicts = _ask([entry.item for entry in key.items], arguments, transport)
    if verdicts is None:
        return
    ids = [entry.id for entry in key.items]
    judged = [_pair(v.judgement) for v in verdicts]
    labels = [[_pair(label) for label in of] for of in given]
    report = AgreementReport(
        labelled=len(ids),
        cases=len({source.case_id for entry in key.items for source in entry.sources}),
        rejected=sum(not all(map(_passes, of)) for of in zip(*labels, strict=True)),
        labellers=tuple(
            Labeller(
                labelled_by=name,
                largest_class=max(Counter(of).values()),
                **compare(ids, of, judged).model_dump(),
            )
            for name, of in zip(names, labels, strict=True)
        ),
        between_labellers=compare(ids, labels[0], labels[1]) if len(labels) == 2 else None,
        judge_model=JUDGE_MODEL,
        judge_prompt_version=JUDGE_PROMPT_VERSION,
        seed=key.seed,
        unreadable=sum(not verdict.readable for verdict in verdicts),
        skipped_cases=Skipped(count=len(key.skipped_cases), ids=key.skipped_cases),
        hard_entries=sum(entry.stratum == "hard" for entry in key.items),
    )
    _write_labels(root, key, names, given, verdicts)
    _merge(root, report.model_dump(mode="json"))
    print(_summary(report))
    # Raw agreement below 90%, in whole numbers.
    first = report.labellers[0]
    if first.agreed * 10 < report.labelled * 9:
        raise SystemExit(
            f"raw agreement {first.agreed}/{report.labelled} is below 90%. The protocol: "
            '"change the prompt on dev, check on 60 new answers" (section 3). Draw them with '
            f"`sheet --exclude {LABELS_PATH}`."
        )


def _ask(
    items: Sequence[JudgeItem], arguments: argparse.Namespace, transport: Transport | None
) -> list[Verdict] | None:
    """The evaluation's judge with its stored replies; None for a dry run."""
    settings = Settings.load()
    records = RecordStore(settings.local_dir / "records.sqlite", settings.recordings_dir)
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
        return None
    if arguments.live:
        ledger = SpendLedger(settings.local_dir / "spend.sqlite")
        llm = LLM(mode="live", ledger=ledger, records=records, transport=transport)
    else:
        llm = LLM(mode="replay", ledger=None, records=records)
    try:
        return judge(items, llm)
    except RecordingMissing:
        raise SystemExit(f"{cost}. Pass --live to pay for them") from None


def _write_labels(
    root: Path,
    key: Key,
    names: Sequence[str],
    given: Sequence[Sequence[Label]],
    verdicts: Sequence[Verdict],
) -> None:
    # Rows of earlier rounds stay: they are published too, and `--exclude` must know them.
    rows = {row.id: row for row in _labelled(root / LABELS_PATH)}
    for position, (entry, verdict) in enumerate(zip(key.items, verdicts, strict=True)):
        rows[entry.id] = LabelledItem(
            id=entry.id,
            claim=entry.item.claim.model_dump(mode="json", exclude={"version_id"}),
            labels=tuple(
                Given(labelled_by=name, **of[position].model_dump(exclude={"id"}))
                for name, of in zip(names, given, strict=True)
            ),
            verdict=Judged(
                condition=verdict.judgement.condition,
                supported=verdict.judgement.supported,
                readable=verdict.readable,
                reason=verdict.reason,
            ),
            judge_prompt_version=JUDGE_PROMPT_VERSION,
        )
    (root / LABELS_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / LABELS_PATH).write_text(
        "".join(
            json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n"
            for row in rows.values()
        ),
        encoding="utf-8",
    )


def _merge(root: Path, part: Mapping[str, JsonValue]) -> None:
    """Write one command's part of the report and keep what the other one wrote."""
    path = root / REPORT_PATH
    kept: dict[str, JsonValue] = {}
    if path.is_file():
        kept = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({**kept, **part}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _summary(report: AgreementReport) -> str:
    lines = [f"{report.unreadable} unreadable verdict(s)"]
    compared: list[tuple[str, Comparison]] = [
        (f"judge against labels by {one.labelled_by}", one) for one in report.labellers
    ]
    if report.between_labellers is not None:
        compared.append(("between the two sets of labels", report.between_labellers))
    for title, found in compared:
        lines.append(title)
        for name, part in (
            ("condition and supported", found),
            ("condition", found.condition),
            ("supported", found.supported),
            ("claim passes", found.passes),
        ):
            kappa = "undefined" if part.cohen_kappa is None else f"{part.cohen_kappa:.2f}"
            lines.append(f"  {name}: {part.agreed}/{report.labelled} agreed, kappa {kappa}")
    return "\n".join(lines)


def _sheet_key(sheet: Path) -> Key:
    path = _key_path(sheet)
    if not path.is_file():
        raise SystemExit(f"{path} is not there: draw the sheet first")
    return Key.model_validate_json(path.read_bytes())


def _read_alterations(path: Path) -> list[Alteration]:
    rows: list[Alteration] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            rows.append(Alteration.model_validate_json(line))
        except ValidationError as error:
            fields = ", ".join(".".join(map(str, e["loc"])) for e in error.errors())
            raise SystemExit(
                f"{path}, line {number}: not an altered claim ({fields}). It has source, "
                "subject, condition and changed"
            ) from None
    if not rows:
        raise SystemExit(f"{path} holds no altered claim")
    return rows


def _from_cases(entry: Entry, case_ids: Sequence[str]) -> bool:
    return any(source.case_id in case_ids for source in entry.sources)


def _pair(judgement: Label | ClaimJudgement) -> _Pair:
    return judgement.condition, judgement.supported


def _passes(pair: _Pair) -> bool:
    condition, supported = pair
    return supported and condition == "consistent"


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

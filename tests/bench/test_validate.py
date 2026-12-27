import json
import stat
import subprocess
import sys
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from millesime.bench.codex_cli import CodexClient, CodexExec, CodexFailed, CodexItem
from millesime.bench.date_phrases import DatePhrase
from millesime.bench.generate import Amount, Candidate, GoldRecord, Passage
from millesime.bench.splits import SplitQuota
from millesime.bench.validate import validate
from millesime.data.corpus import RawVersion
from millesime.llm import LLM, BatchItem, LLMRequest, RawReply, RecordStore, SpendLedger
from millesime.quantities import Unit, find_quantities
from millesime.schema import BenchCase, GoldProposition, GoldQuestion

# Answers every item with its own question, the way the CLI writes its last message to `-o`.
_FAKE_CLI = """#!{python}
import json, sys
args = sys.argv[1:]
prompt = sys.stdin.read()
log = {log!r}
with open(log, "a") as handle:
    handle.write(json.dumps({{"args": args, "prompt": prompt}}) + "\\n")
skip = {skip!r}
lines = ["```"]
for line in prompt.splitlines():
    if line.startswith('{{"id"'):
        item = json.loads(line)
        if item["data"]["q"] not in skip:
            lines.append(json.dumps({{"id": item["id"], "echo": item["data"]["q"]}}))
open(args[args.index("-o") + 1], "w").write("\\n".join(lines))
sys.exit({status})
"""


def fake_cli(directory: Path, *, skip: tuple[str, ...] = (), status: int = 0) -> Path:
    path = directory / "codex"
    path.write_text(
        _FAKE_CLI.format(
            python=sys.executable, log=str(directory / "calls"), skip=skip, status=status
        )
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def calls(directory: Path) -> list[dict]:
    log = directory / "calls"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def client(tmp_path: Path, binary: Path | None) -> CodexClient:
    records = RecordStore(tmp_path / "records.sqlite", tmp_path / "packs")
    return CodexClient(records, None if binary is None else CodexExec(binary))


def items(n: int) -> list[CodexItem]:
    return [CodexItem(f"item-{i}", {"q": f"question {i}"}) for i in range(n)]


def echoes(reply: dict) -> bool:
    return isinstance(reply.get("echo"), str)


def test_items_are_sent_fifty_at_a_time_and_answers_come_back_by_item(tmp_path):
    cli = client(tmp_path, fake_cli(tmp_path))

    replies = cli.ask("Echo.", items(51), valid=echoes)

    assert {key: reply["echo"] for key, reply in replies.items() if reply} == {
        f"item-{i}": f"question {i}" for i in range(51)
    }
    assert len(calls(tmp_path)) == 2
    args = calls(tmp_path)[0]["args"]
    assert args[:4] == ["exec", "-m", "gpt-6.1-sol", "-c"]
    assert 'model_reasoning_effort="low"' in args
    assert args[args.index("-s") + 1] == "read-only"
    assert args[-1] == "-"
    assert "do not use tools" in calls(tmp_path)[0]["prompt"].lower()
    assert "item-0" not in calls(tmp_path)[0]["prompt"]


def test_a_missing_reply_is_asked_once_more_and_then_counts_as_no_answer(tmp_path):
    cli = client(tmp_path, fake_cli(tmp_path, skip=("question 1",)))

    replies = cli.ask("Echo.", items(3), valid=echoes)

    assert replies["item-1"] is None
    assert replies["item-0"] is not None
    assert len(calls(tmp_path)) == 2
    assert "question 0" not in calls(tmp_path)[1]["prompt"]


def test_stored_replies_are_replayed_without_the_cli(tmp_path):
    first = client(tmp_path, fake_cli(tmp_path, skip=("question 1",)))
    live = first.ask("Echo.", items(3), valid=echoes)
    first.export("pack", "Echo.", items(3))

    offline = client(tmp_path / "other", None)
    packed = CodexClient(RecordStore(tmp_path / "empty.sqlite", tmp_path / "packs"), None)

    assert packed.ask("Echo.", items(3), valid=echoes) == live
    with pytest.raises(CodexFailed):
        offline.ask("Echo.", items(3), valid=echoes)


def test_a_failed_run_records_nothing(tmp_path):
    cli = client(tmp_path, fake_cli(tmp_path, status=1))

    with pytest.raises(CodexFailed):
        cli.ask("Echo.", items(2), valid=echoes)

    assert cli.missing("Echo.", items(2)) == items(2)


def test_a_run_without_a_single_usable_line_is_a_failure_and_not_a_verdict(tmp_path):
    cli = client(tmp_path, fake_cli(tmp_path, skip=("question 0", "question 1")))

    with pytest.raises(CodexFailed):
        cli.ask("Echo.", items(2), valid=echoes)

    assert cli.missing("Echo.", items(2)) == items(2)


CGI = "LEGITEXT000006069577"
OLD_DAY, NEW_DAY = date(1998, 3, 12), date(2005, 6, 1)


def version(
    version_id: str, cid: str, num: str, text: str, start: date, end: date = date(2999, 1, 1)
) -> RawVersion:
    return RawVersion(
        version_id=version_id,
        cid=cid,
        num=num,
        status="VIGUEUR",
        html=f"<p>{text}</p>",
        text=text,
        nota="",
        start=start,
        end=end,
        version_no=Decimal(1),
        code_id=CGI,
        section_path="",
    )


def sentence(amount: str) -> str:
    return f"Le droit de visa est fixé à {amount} par visa."


CORPUS = [
    version("old", "c1", "10 A", sentence("350 F"), date(1990, 1, 1), date(2002, 1, 1)),
    version("new", "c1", "10 A", sentence("60 €"), date(2002, 1, 1)),
    version("late", "c2", "20", "La taxe des navires est due chaque année.", date(2000, 1, 1)),
]
PHRASES = (
    DatePhrase(text="le 12 mars 1998", date=OLD_DAY, kind="explicit", distractor=None),
    DatePhrase(text="le 1er juin 2005", date=NEW_DAY, kind="explicit", distractor=None),
)
SIDES = (("old", OLD_DAY, "350", Unit.FRF, "350 F"), ("new", NEW_DAY, "60", Unit.EUR, "60 €"))


def proposition(side: int, **changes: object) -> GoldProposition:
    version_id, on, value, unit, written = SIDES[side]
    text = sentence(written)
    values: dict[str, object] = {
        "on": on,
        "cid": "c1",
        "version_id": version_id,
        "subject": sentence("[MONTANT]"),
        "condition": "",
        "value": value,
        "unit": unit,
        "span": text,
        "span_start": 0,
        "span_end": len(text),
    }
    return GoldProposition.model_validate(values | changes)


def question(number: int, prompt: str, action: str, *props: GoldProposition) -> GoldQuestion:
    return GoldQuestion.model_validate(
        {
            "question_id": f"q-{number}",
            "prompt": prompt,
            "action": action,
            "propositions": props,
        }
    )


def candidate(
    group: str,
    questions: list[GoldQuestion],
    *,
    rank: int = 1,
    phrases: tuple[DatePhrase, ...] = (),
    record: dict[str, object] | None = None,
) -> Candidate:
    case = BenchCase.model_validate(
        {
            "case_id": f"dev-{group}-{rank:04d}",
            "category": "refusal" if group == "outside_corpus" else group,
            "cid": "c1",
            "questions": questions,
            "notes": {},
        }
    )
    gold = GoldRecord.model_validate(
        {"group": group, "split": "dev", "rank": rank, "case": case, "phrases": phrases}
        | (record or {})
    )
    return Candidate(split="dev", group=group, rank=rank, gold=gold, case=case)


def passages(*sides: int) -> dict[str, object]:
    return {
        "passages": tuple(
            Passage(version_id=SIDES[i][0], sections="", intro="", sentence=sentence("[MONTANT]"))
            for i in sides
        ),
        "amounts": tuple(Amount(value=SIDES[i][2], unit=SIDES[i][3]) for i in sides),
    }


ASK = "Quel est le droit de visa dû {} ?"


def twin(
    rank: int = 1, first: str = "", second: str = "", changes: dict[str, object] | None = None
) -> Candidate:
    prompts = (first or ASK.format("le 12 mars 1998"), second or ASK.format("le 1er juin 2005"))
    props = (proposition(0, **(changes or {})), proposition(1))
    return candidate(
        "explicit_twin",
        [question(n + 1, prompts[n], "answer", props[n]) for n in range(2)],
        rank=rank,
        phrases=PHRASES,
        record=passages(0, 1),
    )


def dateless(prompt: str = "Quel est le droit de visa ?") -> Candidate:
    return candidate("dateless", [question(1, prompt, "ask")], record=passages(0, 1))


def outside(prompt: str = "Quel est le SMIC applicable le 12 mars 1998 ?") -> Candidate:
    return candidate("outside_corpus", [question(1, prompt, "refuse")], phrases=PHRASES[:1])


def refusal(num: str, on: date, written: str) -> Candidate:
    phrase = DatePhrase(text=written, date=on, kind="explicit", distractor=None)
    prompt = f"Quel taux prévoit l'article {num} du CGI {written} ?"
    return candidate(
        "refusal",
        [question(1, prompt, "refuse")],
        phrases=(phrase,),
        record={"code": "CGI", "article_num": num},
    )


def reads_the_text(data: dict) -> dict:
    """A careful reader: the first amount of each text, or that a date is missing."""
    if "texts" not in data:
        return {"in_corpus": False}
    if len(data["texts"]) == 2 and "label" not in data["texts"][0]:
        return {"status": "depends_on_date", "amounts": []}
    amounts = []
    for shown in data["texts"]:
        found = find_quantities(shown["text"])[0]
        amounts.append(
            {"value": str(found.value), "unit": found.unit.value, "quote": shown["text"]}
        )
    return {"status": "answer", "amounts": amounts}


class Vendor:
    def __init__(self, answer: Callable[[dict], dict] = reads_the_text) -> None:
        self.answer = answer
        self.seen: list[dict] = []
        self.batches: dict[str, dict[str, LLMRequest]] = {}

    def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
        raise NotImplementedError

    def submit_batch(self, requests):
        batch_id = f"b{len(self.batches)}"
        self.batches[batch_id] = dict(requests)
        return batch_id

    def batch_ended(self, batch_id):
        return True

    def batch_results(self, batch_id):
        for key, request in self.batches[batch_id].items():
            data = json.loads(request.prompt)
            self.seen.append(data)
            text = json.dumps(self.answer(data))
            reply = RawReply(text=text, stop_reason="end_turn", input_tokens=10, output_tokens=10)
            yield BatchItem(key, reply, None)

    def codex(self, prompt: str) -> str:
        lines = []
        for line in prompt.splitlines():
            if line.startswith('{"id"'):
                item = json.loads(line)
                self.seen.append(item["data"])
                lines.append(json.dumps({"id": item["id"]} | self.answer(item["data"])))
        return "\n".join(lines)


def run(
    tmp_path: Path,
    candidates: list[Candidate],
    claude: Vendor | None = None,
    gpt: Vendor | None = None,
    quota: int = 5,
    corpus: list[RawVersion] = CORPUS,
):
    claude, gpt = claude or Vendor(), gpt or Vendor()
    llm = LLM(
        mode="live",
        ledger=SpendLedger(tmp_path / "spend.sqlite"),
        records=RecordStore(tmp_path / "records.sqlite", None),
        transport=claude,
    )
    codex = CodexClient(RecordStore(tmp_path / "codex.sqlite", None), gpt.codex)
    quotas = SplitQuota(
        explicit_twin=quota,
        implicit_date=quota,
        comparison=quota,
        refusal=quota,
        outside_corpus=quota,
        dateless=quota,
    )
    return validate(candidates, corpus, quotas, llm, codex, poll_seconds=0)


def removals(result, group: str) -> dict:
    return result.report[group]["removed"]


def test_good_candidates_of_every_kind_are_kept(tmp_path):
    candidates = [
        twin(),
        refusal("20", date(1995, 5, 2), "le 2 mai 1995"),
        outside(),
        dateless(),
    ]

    result = run(tmp_path, candidates)

    assert [case.case_id for case in result.kept] == [c.case.case_id for c in candidates if c.case]
    assert result.report["explicit_twin"] == {
        "candidates": 1,
        "removed": {},
        "kept": 1,
        "quota": 5,
        "not_needed": 0,
    }


def test_answerers_see_only_the_question_and_the_gold_text(tmp_path):
    claude = Vendor()

    run(tmp_path, [twin()], claude)

    assert claude.seen == [
        {"question": ASK.format("le 12 mars 1998"), "texts": [{"text": sentence("350 F")}]},
        {"question": ASK.format("le 1er juin 2005"), "texts": [{"text": sentence("60 €")}]},
    ]


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (
            twin(first="Selon l'article 10 A, quel droit est dû le 12 mars 1998 ?"),
            "article_reference",
        ),
        (twin(first="Quel droit la loi n° 98-12 fixe-t-elle le 12 mars 1998 ?"), "law_number"),
        (twin(first="Quel droit de visa est dû en mars ?"), "date_words"),
        (twin(first="Le droit de 350 francs vaut-il le 12 mars 1998 ?"), "gold_amount"),
        (twin(first="Le droit de soixante euros vaut-il le 12 mars 1998 ?"), "gold_amount"),
        (twin(first="Quel visa est taxé le 12 mars 1998 ?"), "twin_differs"),
    ],
)
def test_a_question_that_gives_itself_away_is_removed(tmp_path, bad, reason):
    result = run(tmp_path, [bad])

    assert removals(result, "explicit_twin") == {f"script:{reason}": 1}
    assert result.kept == []


def test_a_dateless_amount_may_occur_twice_in_its_version(tmp_path):
    repeated = version(
        "old",
        "c1",
        "10 A",
        f"{sentence('350 F')} La caution est de 350 F.",
        date(1990, 1, 1),
        date(2002, 1, 1),
    )

    result = run(tmp_path, [dateless()], corpus=[repeated, *CORPUS[1:]])

    assert removals(result, "dateless") == {}


def test_a_dateless_side_must_stand_in_its_version(tmp_path):
    reworded = version("new", "c1", "10 A", "Le visa coûte 60 €.", date(2002, 1, 1))

    result = run(tmp_path, [dateless()], corpus=[CORPUS[0], reworded, CORPUS[2]])

    assert removals(result, "dateless") == {"gold:sentence_not_in_version": 1}


def test_a_dateless_question_with_a_date_is_removed(tmp_path):
    result = run(tmp_path, [dateless("Quel était le droit de visa en 1998 ?")])

    assert removals(result, "dateless") == {"script:dateless_has_date": 1}


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"version_id": "new", "span": sentence("60 €")}, "version_not_in_force"),
        ({"span_start": 3}, "span"),
        ({"value": "60", "unit": Unit.EUR}, "amount_not_unique"),
    ],
)
def test_gold_that_the_corpus_does_not_bear_out_is_removed(tmp_path, changes, reason):
    result = run(tmp_path, [twin(changes=changes)])

    assert removals(result, "explicit_twin") == {f"gold:{reason}": 1}


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (refusal("10 A", date(1995, 5, 2), "le 2 mai 1995"), "article_in_force"),
        (refusal("20", date(2004, 5, 2), "le 2 mai 2004"), "article_in_force"),
    ],
)
def test_a_refusal_of_an_article_in_force_is_removed(tmp_path, bad, reason):
    result = run(tmp_path, [bad])

    assert removals(result, "refusal") == {f"gold:{reason}": 1}


@pytest.mark.parametrize("vendor", ["claude", "gpt"])
def test_one_vendor_missing_one_twin_amount_removes_the_case(tmp_path, vendor):
    def wrong_on_the_second(data: dict) -> dict:
        reply = reads_the_text(data)
        if "2005" in data["question"]:
            reply["amounts"][0]["value"] = "61"
        return reply

    wrong = Vendor(wrong_on_the_second)

    result = run(
        tmp_path,
        [twin()],
        claude=wrong if vendor == "claude" else None,
        gpt=wrong if vendor == "gpt" else None,
    )

    assert removals(result, "explicit_twin") == {f"{vendor}:not_gold": 1}


def test_a_dateless_question_must_be_seen_to_depend_on_a_date(tmp_path):
    def guesses(data: dict) -> dict:
        return reads_the_text({**data, "texts": data["texts"][:1]})

    result = run(tmp_path, [dateless()], gpt=Vendor(guesses))

    assert removals(result, "dateless") == {"gpt:not_gold": 1}


def test_an_outside_question_a_vendor_places_in_the_corpus_is_removed(tmp_path):
    result = run(tmp_path, [outside()], claude=Vendor(lambda data: {"in_corpus": True}))

    assert removals(result, "outside_corpus") == {"claude:in_corpus": 1}


def test_quotas_are_filled_in_rank_order_and_the_rest_is_not_asked(tmp_path):
    bad = twin(rank=1, first="Selon l'article 10 A, quel droit le 12 mars 1998 ?")
    candidates = [twin(rank=3), bad, twin(rank=2), twin(rank=4)]
    candidates.append(Candidate(split="dev", group="explicit_twin", rank=5, rejected="unusable"))

    result = run(tmp_path, candidates, quota=2)

    assert [case.case_id[-1] for case in result.kept] == ["2", "3"]
    assert result.report["explicit_twin"] == {
        "candidates": 5,
        "removed": {"script:article_reference": 1},
        "kept": 2,
        "quota": 2,
        "not_needed": 2,
    }


def test_validation_never_calls_our_retriever():
    code = (
        "import sys, millesime.bench.validate;"
        "print([m for m in sys.modules if m.startswith(("
        "'millesime.retrieval', 'millesime.agent', 'millesime.answer'))])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert done.stdout.strip() == "[]"

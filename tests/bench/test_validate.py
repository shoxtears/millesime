import json
import stat
import subprocess
import sys
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest
from pydantic import ValidationError

from millesime.bench.codex_cli import CodexClient, CodexExec, CodexFailed, CodexItem
from millesime.bench.date_phrases import DatePhrase
from millesime.bench.generate import Amount, Candidate, GoldRecord, Passage, Wording
from millesime.bench.masking import replies_dir
from millesime.bench.splits import SplitQuota
from millesime.bench.validate import (
    _GoldReply,
    _RivalReply,
    candidates_path,
    projection,
    validate,
)
from millesime.config import Settings
from millesime.data.corpus import RawVersion
from millesime.llm import LLM, BatchItem, LLMRequest, RawReply, RecordStore, SpendLedger
from millesime.quantities import Unit, find_quantities, parse_quantity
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


def test_items_that_must_stay_apart_go_to_different_runs(tmp_path):
    cli = client(tmp_path, fake_cli(tmp_path))
    sent = [
        CodexItem("a", {"q": "a"}, apart=frozenset({"art-1"})),
        CodexItem("b", {"q": "b"}, apart=frozenset({"art-1", "art-2"})),
        CodexItem("c", {"q": "c"}, apart=frozenset({"art-3"})),
    ]

    replies = cli.ask("Echo.", sent, valid=echoes)

    assert all(replies.values())
    prompts = [call["prompt"] for call in calls(tmp_path)]
    assert len(prompts) == 2
    assert '"q": "a"' in prompts[0]
    assert '"q": "c"' in prompts[0]
    assert '"q": "b"' in prompts[1]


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


def dateless(prompt: str = "Quel est le droit de visa ?", rank: int = 1) -> Candidate:
    asked = [question(1, prompt, "ask")]
    return candidate("dateless", asked, rank=rank, record=passages(0, 1))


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
    if "passages" in data:
        named = [p for p in data["passages"] if "droit de visa" in p["text"]]
        found = [(p["label"], find_quantities(p["text"])[0]) for p in named]
        return {
            "passages": [
                {"label": label, "value": str(q.value), "unit": q.unit.value} for label, q in found
            ]
        }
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
        self.prompts: list[list[dict]] = []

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
        self.prompts.append(
            [json.loads(line)["data"] for line in prompt.splitlines() if line.startswith('{"id"')]
        )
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
    answerable: int = 0,
):
    """`answerable` defaults to no target, so that the shortfall rule cuts nothing."""
    claude, gpt = claude or Vendor(), gpt or Vendor()
    llm = LLM(
        mode="live",
        ledger=SpendLedger(tmp_path / "spend.sqlite"),
        records=RecordStore(tmp_path / "records.sqlite", None),
        transport=claude,
    )
    codex = CodexClient(RecordStore(tmp_path / "codex.sqlite", None), gpt.codex)
    return validate(candidates, corpus, quotas(quota, answerable), llm, codex, poll_seconds=0)


def quotas(quota: int, answerable: int) -> SplitQuota:
    return SplitQuota(
        explicit_twin=answerable,
        implicit_date=0,
        comparison=0,
        refusal=quota,
        outside_corpus=quota,
        dateless=quota,
    )


def removals(result, group: str) -> dict:
    return result.report[group]["removed"]


def test_good_candidates_of_every_kind_are_kept(tmp_path):
    candidates = [
        twin(),
        refusal("20", date(1995, 5, 2), "le 2 mai 1995"),
        outside(),
        dateless(),
    ]

    result = run(tmp_path, candidates, answerable=1)

    assert [case.case_id for case in result.kept] == [c.case.case_id for c in candidates if c.case]
    assert result.report["explicit_twin"] == {
        "candidates": 1,
        "removed": {},
        "kept": 1,
        "quota": 1,
        "not_needed": 0,
        "wordings": {"first": {"faults": {}, "kept": 1}, "second": {"faults": {}, "kept": 0}},
    }


def test_answerers_see_only_the_question_and_the_gold_text(tmp_path):
    claude = Vendor()

    run(tmp_path, [twin()], claude, answerable=5)

    answered = [data for data in claude.seen if "texts" in data]
    assert answered == [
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
    result = run(tmp_path, [bad], answerable=5)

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


def test_a_day_of_every_year_is_no_date_for_a_dateless_question(tmp_path):
    result = run(tmp_path, [dateless("Quel est le droit de visa dû au 15 octobre ?")])

    assert removals(result, "dateless") == {}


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
    result = run(tmp_path, [twin(changes=changes)], answerable=5)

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
        answerable=5,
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

    result = run(tmp_path, candidates, answerable=2)

    assert [case.case_id[-1] for case in result.kept] == ["2", "3"]
    assert result.report["explicit_twin"] == {
        "candidates": 5,
        "removed": {"script:article_reference": 1},
        "kept": 2,
        "quota": 2,
        "not_needed": 2,
        "wordings": {
            "first": {"faults": {"script:article_reference": 1}, "kept": 2},
            "second": {"faults": {}, "kept": 0},
        },
    }


SENTENCE_ELSEWHERE = version("other", "c3", "41 M", sentence("350 F"), date(1990, 1, 1))
ANOTHER_RATE = version(
    "another", "c4", "41 N", "Le droit de visa est fixé à 20 F par visa.", date(1990, 1, 1)
)


@pytest.mark.parametrize(
    ("second", "reason"),
    [(SENTENCE_ELSEWHERE, "rival_same_amount"), (ANOTHER_RATE, "rival_other_amount")],
)
def test_a_case_with_a_second_valid_article_is_removed(tmp_path, second, reason):
    claude, gpt = Vendor(), Vendor()

    result = run(tmp_path, [twin()], claude, gpt, corpus=[*CORPUS, second], answerable=5)

    assert removals(result, "explicit_twin") == {f"claude:{reason}": 1}
    assert not any("passages" in data for data in gpt.seen)


def test_the_second_vendor_alone_can_find_the_rival(tmp_path):
    def overlooks_the_consular_fee(data: dict) -> dict:
        reply = reads_the_text(data)
        if "passages" in data:
            ordinary = [p["label"] for p in data["passages"] if "visa est" in p["text"]]
            reply["passages"] = [p for p in reply["passages"] if p["label"] in ordinary]
        return reply

    consular = version(
        "other",
        "c3",
        "41 M",
        "Le droit de visa consulaire est fixé à 350 F par visa.",
        date(1990, 1, 1),
    )

    result = run(
        tmp_path,
        [twin()],
        claude=Vendor(overlooks_the_consular_fee),
        corpus=[*CORPUS, consular],
        answerable=5,
    )

    assert removals(result, "explicit_twin") == {"gpt:rival_same_amount": 1}


def test_each_date_is_checked_against_passages_in_force_that_day(tmp_path):
    claude = Vendor()
    unrelated = [
        version(f"u{n}", f"u{n}", str(100 + n), f"La redevance {n} est due.", date(1990, 1, 1))
        for n in range(9)
    ]

    result = run(tmp_path, [twin()], claude, corpus=[*CORPUS, *unrelated], answerable=5)

    shown = [data for data in claude.seen if "passages" in data]
    assert [data["date"] for data in shown] == ["1998-03-12", "2005-06-01"]
    assert [len(data["passages"]) for data in shown] == [6, 6]
    assert all(len(p["text"]) <= 1200 for data in shown for p in data["passages"])
    assert [case.case_id for case in result.kept] == ["dev-explicit_twin-0001"]


def test_two_places_go_to_the_closest_passages_whatever_their_amount(tmp_path):
    claude = Vendor()
    same = [
        version(f"s{n}", f"s{n}", f"6{n}", f"La taxe {n} est de 350 F.", date(1990, 1, 1))
        for n in range(6)
    ]
    close = version(
        "other",
        "c3",
        "41 M",
        "Le droit de visa consulaire est fixé à 500 F par visa.",
        date(1990, 1, 1),
    )

    run(tmp_path, [twin()], claude, corpus=[*CORPUS, *same, close], answerable=5)

    first = next(data for data in claude.seen if "passages" in data)
    shown = [p["text"] for p in first["passages"]]
    assert close.text in shown
    assert len(set(shown)) == len(shown) == 6
    assert sum("La taxe" in text for text in shown) == 4


def test_the_halves_of_a_twin_and_texts_of_one_article_never_share_a_prompt(tmp_path):
    gpt = Vendor()

    run(tmp_path, [twin()], gpt=gpt, answerable=5)

    assert [len(prompt) for prompt in gpt.prompts] == [1, 1, 1, 1]


def test_a_shortfall_of_answerable_cases_cuts_the_others_in_proportion(tmp_path):
    candidates = [twin(), *[dateless(rank=n) for n in (3, 1, 2)]]

    result = run(tmp_path, candidates, quota=3, answerable=2)

    assert [case.case_id for case in result.kept] == [
        "dev-explicit_twin-0001",
        "dev-dateless-0001",
        "dev-dateless-0002",
    ]
    assert result.report["dateless"]["kept"] == 2
    assert result.report["shortfall"] == {
        "answerable_planned": 2,
        "answerable_reached": 1,
        "dateless": {"planned": 3, "reached": 3, "cut": 1},
    }


def test_closed_splits_stay_out_of_the_tracked_tree(tmp_path):
    settings = Settings(local_dir=tmp_path / "local")

    for split in ("calibration", "test"):
        assert candidates_path(settings, split).is_relative_to(settings.local_dir)
        assert replies_dir(settings, split).is_relative_to(settings.local_dir)
    assert replies_dir(settings, "fiscalqa_masked").is_relative_to(settings.local_dir)
    assert replies_dir(settings, "dev").parts[0] == "data"
    assert candidates_path(settings, "dev").parts[0] == "data"


def test_the_dry_run_prices_both_live_stages_without_showing_a_question(tmp_path):
    records = RecordStore(tmp_path / "records.sqlite", None)
    codex = CodexClient(RecordStore(tmp_path / "codex.sqlite", None), None)

    lines = projection([twin(), dateless()], CORPUS, quotas(5, 5), records, codex)

    text = "\n".join(lines)
    assert "answerers: Claude 3 requests" in text
    assert "rivals: Claude 2 requests" in text
    assert "droit de visa" not in text


def test_validation_never_calls_our_retriever():
    code = (
        "import sys, millesime.bench.validate;"
        "print([m for m in sys.modules if m.startswith(("
        "'millesime.retrieval', 'millesime.agent', 'millesime.answer'))])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert done.stdout.strip() == "[]"


def reworded(first: Candidate, fault: str) -> Candidate:
    """The second wording of a case: what `generate --rewrite` appends."""
    assert first.case is not None
    case = first.case.model_copy(update={"notes": {"wording": "2"}})
    return first.model_copy(update={"case": case, "attempt": 2, "first_fault": fault})


NAMES_THE_ARTICLE = "Selon l'article 10 A, quel droit le 12 mars 1998 ?"


def test_a_failed_wording_is_listed_with_its_question(tmp_path):
    result = run(tmp_path, [twin(first=NAMES_THE_ARTICLE)], answerable=5)

    (failure,) = result.failures
    assert (failure.case_id, failure.fault) == (
        "dev-explicit_twin-0001",
        "script:article_reference",
    )
    assert failure.questions == (NAMES_THE_ARTICLE, ASK.format("le 1er juin 2005"))
    assert failure.rivals == ()


def test_faults_of_the_gold_and_of_the_corpus_are_not_reworded(tmp_path):
    claude = Vendor(lambda data: {"in_corpus": True} if "texts" not in data else {})
    bad_gold = twin(changes={"version_id": "new"})

    result = run(tmp_path, [bad_gold, outside()], claude, answerable=5)

    assert removals(result, "outside_corpus") == {"claude:in_corpus": 1}
    assert removals(result, "explicit_twin") == {"gold:version_not_in_force": 1}
    assert result.failures == []


@pytest.mark.parametrize(("rejected", "listed"), [("copies_text", 1), ("unusable", 0)])
def test_only_a_script_check_of_the_generator_is_a_fault_of_the_wording(tmp_path, rejected, listed):
    wording = Wording(usable=True, reason="ok", question="Quel est le droit {DATE} ?")
    failed = twin().model_copy(update={"case": None, "rejected": rejected, "wording": wording})

    result = run(tmp_path, [failed], answerable=5)

    assert [f.questions for f in result.failures] == [("Quel est le droit {DATE} ?",)] * listed


def test_a_rival_fault_is_listed_with_the_passages_the_vendors_named(tmp_path):
    result = run(tmp_path, [twin()], corpus=[*CORPUS, ANOTHER_RATE], answerable=5)

    (failure,) = result.failures
    assert failure.fault == "claude:rival_other_amount"
    assert failure.rivals == (ANOTHER_RATE.text,)


def test_no_more_than_three_rival_passages_are_listed(tmp_path):
    others = [
        version(
            f"o{n}", f"o{n}", f"5{n}", f"Le droit de visa {n} est de {n + 2} F.", date(1990, 1, 1)
        )
        for n in range(5)
    ]

    result = run(tmp_path, [twin()], corpus=[*CORPUS, *others], answerable=5)

    assert len(result.failures[0].rivals) == 3


def test_the_latest_wording_is_judged_and_keeps_the_place_before_the_reserve(tmp_path):
    first = twin(rank=1, first=NAMES_THE_ARTICLE)
    candidates = [first, twin(rank=2), reworded(twin(rank=1), "script:article_reference")]

    result = run(tmp_path, candidates, quota=1, answerable=1)

    assert [case.case_id for case in result.kept] == ["dev-explicit_twin-0001"]
    assert result.report["explicit_twin"]["candidates"] == 2
    assert result.report["explicit_twin"]["wordings"] == {
        "first": {"faults": {"script:article_reference": 1}, "kept": 0},
        "second": {"faults": {}, "kept": 1},
    }


def test_a_second_failure_is_final(tmp_path):
    first = twin(first=NAMES_THE_ARTICLE)
    second = reworded(first, "claude:not_gold")

    result = run(tmp_path, [first, second], answerable=5)

    assert result.failures == []
    assert result.report["explicit_twin"]["wordings"] == {
        "first": {"faults": {"claude:not_gold": 1}, "kept": 0},
        "second": {"faults": {"script:article_reference": 1}, "kept": 0},
    }


def test_a_second_run_asks_only_about_the_new_wording(tmp_path):
    untouched, first = twin(rank=2), twin(rank=1, first=NAMES_THE_ARTICLE)
    run(tmp_path, [first, untouched], answerable=2)
    claude, gpt = Vendor(), Vendor()
    second = reworded(
        twin(
            rank=1,
            first="Quel droit est dû par visa le 12 mars 1998 ?",
            second="Quel droit est dû par visa le 1er juin 2005 ?",
        ),
        "script:article_reference",
    )

    result = run(tmp_path, [first, untouched, second], claude, gpt, answerable=2)

    assert len(result.kept) == 2
    assert second.case is not None
    for vendor in (claude, gpt):
        asked = [data["question"] for data in vendor.seen]
        assert asked
        assert set(asked) <= {prompt.prompt for prompt in second.case.questions}


def amounts_as_numbers(data: dict) -> dict:
    """GPT writes amounts as JSON numbers, not as the strings asked for."""
    reply = reads_the_text(data)
    for amount in [*reply.get("amounts", []), *reply.get("passages", [])]:
        value = float(amount["value"])
        amount["value"] = int(value) if value.is_integer() else value
    return reply


def test_amounts_written_as_json_numbers_are_read(tmp_path):
    gpt = Vendor(amounts_as_numbers)

    result = run(tmp_path, [twin()], gpt=gpt, answerable=5)

    assert [case.case_id for case in result.kept] == ["dev-explicit_twin-0001"]
    assert gpt.seen


@pytest.mark.parametrize(
    ("written", "value", "unit"),
    [
        ("20", "20", "EUR"),
        ("25.66", "25,66", "EUR"),
        ("0.125", "0,125", "%"),
        ("1.125", "1,125", "%"),
        ("1200", "1200", "EUR"),
        ("20.0", "20", "EUR"),
        ('"25,66"', "25,66", "EUR"),
    ],
)
def test_a_number_in_a_reply_keeps_its_decimal_point(written, value, unit):
    gold = f'{{"status":"answer","amounts":[{{"value":{written},"unit":"{unit}","quote":"q"}}]}}'
    rival = f'{{"passages":[{{"label":"P1","value":{written},"unit":"{unit}"}}]}}'

    (amount,) = _GoldReply.model_validate_json(gold).amounts
    (named,) = _RivalReply.model_validate_json(rival).passages

    assert (amount.value, named.value) == (value, value)
    quantity = parse_quantity(amount.value, unit)
    assert quantity is not None
    assert quantity.value == Fraction(written.strip('"').replace(",", "."))


def test_a_boolean_is_no_amount():
    with pytest.raises(ValidationError):
        _RivalReply.model_validate_json('{"passages":[{"label":"P1","value":true,"unit":"%"}]}')


def test_a_run_without_a_usable_line_keeps_the_raw_reply_outside_the_repository(tmp_path):
    cli = client(tmp_path, fake_cli(tmp_path))

    with pytest.raises(CodexFailed) as failure:
        cli.ask("Echo.", items(2), valid=lambda reply: False)

    log = Path(str(failure.value).split("see ")[1])
    assert '"echo": "question 1"' in log.read_text()
    assert not log.is_relative_to(Path.cwd())
    log.unlink()

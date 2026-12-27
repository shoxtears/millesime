from datetime import date

import pytest

from millesime.evals.cases import JudgeItem
from millesime.evals.judge import judge
from millesime.llm import (
    LLM,
    BatchItem,
    BatchItemsFailed,
    RawReply,
    RecordStore,
    SpendLedger,
)
from millesime.quantities import Unit
from millesime.schema import Claim, GoldProposition


class Batches:
    def __init__(self, *texts):
        self.texts = list(texts)
        self.requests = []
        self._open = {}

    def send(self, request, *, timeout):
        raise AssertionError("the judge runs as a batch")

    def submit_batch(self, requests):
        batch_id = f"batch-{len(self._open)}"
        self._open[batch_id] = dict(requests)
        return batch_id

    def batch_ended(self, batch_id):
        return True

    def batch_results(self, batch_id):
        for custom_id, request in self._open[batch_id].items():
            self.requests.append(request)
            reply = RawReply(
                text=self.texts.pop(0), stop_reason="end_turn", input_tokens=10, output_tokens=5
            )
            yield BatchItem(custom_id, reply, None)


def llm(transport, directory):
    return LLM(
        mode="live",
        ledger=SpendLedger(directory / "ledger.sqlite"),
        records=RecordStore(directory / "records.sqlite", None),
        transport=transport,
    )


def item(question_id, index=0):
    text = "Le taux est fixé à 12 % pour les jardins clos."
    return JudgeItem(
        question_id=question_id,
        claim_index=index,
        claim=Claim(
            on=date(2012, 3, 1),
            version_id="LEGIARTI-1",
            subject="taux",
            condition="jardins clos",
            value="12",
            unit="%",
            quote=text,
        ),
        propositions=(
            GoldProposition(
                on=date(2012, 3, 1),
                cid="CID",
                version_id="LEGIARTI-1",
                subject="taux",
                condition="jardins clos",
                value="12",
                unit=Unit.PERCENT,
                span=text,
                span_start=0,
                span_end=len(text),
            ),
        ),
        version_text=text,
    )


GOOD = '{"condition": "consistent", "supported": true, "reason": "ok"}'


def test_judges_in_a_batch_and_cannot_tell_who_wrote_the_claim(tmp_path):
    transport = Batches(GOOD)

    verdicts = judge([item("q1"), item("q2", 3)], llm(transport, tmp_path))

    assert [(v.question_id, v.judgement.claim_index) for v in verdicts] == [("q1", 0), ("q2", 3)]
    assert all(v.readable and v.judgement.condition == "consistent" for v in verdicts)
    (request,) = transport.requests
    assert (request.model, request.effort, request.stage) == ("claude-opus-5-6", "low", "judge")
    assert request.max_tokens >= 4000
    assert "q1" not in request.prompt
    assert "LEGIARTI" not in request.prompt
    assert "jardins clos" in request.prompt


def test_the_same_claim_from_two_systems_is_judged_and_paid_once(tmp_path):
    transport = Batches(GOOD)

    first, second = judge([item("q1"), item("q2")], llm(transport, tmp_path))

    assert len(transport.requests) == 1
    assert first.judgement == second.judgement
    assert second.cost_nanousd == 0 < first.cost_nanousd


def test_an_unreadable_verdict_is_asked_again_then_counted_against_the_claim(tmp_path):
    transport = Batches("no", "still no")

    (verdict,) = judge([item("q1")], llm(transport, tmp_path))

    assert not verdict.readable
    assert not verdict.judgement.supported
    assert [r.sample for r in transport.requests] == [0, 100]


def distinct(count):
    base = item("q")
    return [
        base.model_copy(
            update={
                "claim_index": n,
                "claim": base.claim.model_copy(update={"condition": f"case {n}"}),
            }
        )
        for n in range(count)
    ]


class Watched(Batches):
    """Notes how many replies were read before each submission; batch `down` fails."""

    def __init__(self, *texts, down=None):
        super().__init__(*texts)
        self.down = down
        self.read_before = []

    def submit_batch(self, requests):
        self.read_before.append(len(self.requests))
        return super().submit_batch(requests)

    def batch_results(self, batch_id):
        if batch_id == self.down:
            return (BatchItem(custom_id, None, "overloaded") for custom_id in self._open[batch_id])
        return super().batch_results(batch_id)


def test_each_chunk_of_claims_is_settled_before_the_next_is_reserved(tmp_path):
    transport = Watched(*[GOOD] * 120)

    verdicts = judge(distinct(120), llm(transport, tmp_path))

    assert [len(batch) for batch in transport._open.values()] == [50, 50, 20]
    assert transport.read_before == [0, 50, 100]
    assert len(verdicts) == 120
    assert all(v.readable for v in verdicts)


def test_a_failed_chunk_keeps_the_finished_ones_and_a_rerun_pays_for_the_rest(tmp_path):
    with pytest.raises(BatchItemsFailed):
        judge(distinct(60), llm(Watched(*[GOOD] * 50, down="batch-1"), tmp_path))
    again = Watched(*[GOOD] * 10)

    verdicts = judge(distinct(60), llm(again, tmp_path))

    assert [len(batch) for batch in again._open.values()] == [10]
    assert all(v.readable for v in verdicts)

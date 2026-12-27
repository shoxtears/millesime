import pytest
from api_fakes import QUESTION, TODAY, Scripted, answer, scripted_llm

from millesime.agent import single_pass
from millesime.agent.trace import listening
from millesime.retrieval.arms import build
from millesime.store.query import Store

pytestmark = pytest.mark.db


def test_a_listener_hears_each_step_as_it_finishes(connection, tmp_path):
    transport = Scripted({"answer": [answer(), answer()]})
    system = single_pass(
        build("bm25", connection), Store(connection), scripted_llm(transport, tmp_path), today=TODAY
    )
    heard = []

    with listening(lambda step: heard.append((step.node, len(transport.sent)))):
        outcome = system.run(QUESTION)

    assert [node for node, _ in heard] == [step.node for step in outcome.steps]
    # Heard during the run, not after it: the search is announced before the model is asked.
    assert dict(heard)["search"] == 0
    heard.clear()
    system.run(QUESTION, sample=1)
    assert heard == []

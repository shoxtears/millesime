from collections.abc import Sequence
from datetime import date

from agent_fakes import Articles, FakeRetriever, Scripted, answer, evidence, plan, scripted_llm

from millesime.agent import agent
from millesime.agent.depth_replay import (
    KeptScores,
    ReadOnlyRecords,
    Replay,
    Replayed,
    replay_question,
    verdict,
)
from millesime.retrieval.hits import Hit

QUESTION = "Quel était le taux de la taxe sur les jardins au 1er mars 2012 ?"


class Reordered(FakeRetriever):
    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        return super().search(query, as_of, k)[::-1]


def stored_run(directory):
    """One recorded run of the agent, and a replay over its records."""
    articles = Articles()
    transport = Scripted(
        {
            "plan": [plan("taxe jardins")],
            "evidence": [evidence(True, "P1")],
            "answer": [answer(("P1", "2012-03-01", "OLD900"))],
        }
    )
    recorded = agent(FakeRetriever(articles), articles, scripted_llm(transport, directory))
    outcome = recorded.run(QUESTION)
    # A transport that fails on any request: the replay must not reach it.
    untouched = Scripted({})
    llm = Replay(ReadOnlyRecords(directory / "records.sqlite", None), untouched)
    return articles, outcome, llm, untouched


def systems(articles, llm, **retrievers):
    return {
        depth: agent(retrievers.get(f"at_{depth}", FakeRetriever)(articles), articles, llm)
        for depth in (40, 16, 8)
    }


def test_unchanged_prompts_give_same(tmp_path):
    articles, outcome, llm, untouched = stored_run(tmp_path)

    found = replay_question(systems(articles, llm), llm, outcome)

    assert found == {16: "same", 8: "same"}
    assert untouched.sent == []


def test_a_changed_order_gives_changed_without_reaching_a_transport(tmp_path):
    articles, outcome, llm, untouched = stored_run(tmp_path)

    found = replay_question(systems(articles, llm, at_8=Reordered), llm, outcome)

    assert found == {16: "same", 8: "same_passages_other_order_or_text"}
    assert untouched.sent == []


def test_a_control_that_does_not_come_back_is_left_out(tmp_path):
    articles, outcome, llm, untouched = stored_run(tmp_path)

    assert replay_question(systems(articles, llm, at_40=Reordered), llm, outcome) is None
    assert untouched.sent == []


def test_another_prompt_with_a_stored_reply_and_the_same_answer_is_counted_apart(tmp_path):
    articles, outcome, llm, _ = stored_run(tmp_path)
    transport = Scripted(
        {
            "plan": [plan("taxe jardins")],
            "evidence": [evidence(True, "P2")],
            "answer": [answer(("P2", "2012-03-01", "OLD900"))],
        }
    )
    # Another run left the replies to the reordered prompts in the same store.
    other = agent(Reordered(articles), articles, scripted_llm(transport, tmp_path)).run(QUESTION)
    assert other.answer == outcome.answer

    found = replay_question(systems(articles, llm, at_8=Reordered), llm, outcome)

    assert found == {16: "same", 8: "other_prompt_same_answer"}
    assert (
        verdict([Replayed("dev", "agent", str(n), True, 1, found) for n in range(5)], 8)[
            "fully_right_cases_with_a_changed_question"
        ]
        == 0
    )


def cases(changed: int, failed: int = 0) -> list[Replayed]:
    def case(number: int, result: str | None) -> Replayed:
        depths = None if result is None else {16: result, 8: result}
        return Replayed("dev", "agent", f"case-{number}", True, 1, depths)

    return [
        *(case(n, "not_compared") for n in range(changed)),
        *(case(changed + n, None) for n in range(failed)),
        case(99, "same"),
    ]


def test_the_rule_passes_at_two_cases_and_not_at_three():
    assert verdict(cases(2), 8)["verdict"] == "passes"
    assert verdict(cases(3), 8)["verdict"] == "undecided"


def test_a_failed_control_that_could_tip_the_rule_leaves_it_undecided():
    assert verdict(cases(1, failed=1), 8)["verdict"] == "passes"
    assert verdict(cases(2, failed=1), 8)["verdict"] == "undecided"


def test_a_pair_is_scored_once_and_kept(tmp_path):
    class Counting:
        key = "fake"

        def __init__(self) -> None:
            self.asked: list[str] = []

        def score(self, query: str, passages: Sequence[str]) -> list[float]:
            self.asked += passages
            return [float(len(p)) for p in passages]

    first, second = Counting(), Counting()

    assert KeptScores(first, tmp_path / "s.sqlite").score("q", ["a", "bb"]) == [1.0, 2.0]
    assert KeptScores(second, tmp_path / "s.sqlite").score("q", ["bb", "ccc"]) == [2.0, 3.0]
    assert second.asked == ["ccc"]

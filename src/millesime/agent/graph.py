"""The agent: plan, search, judge the evidence, search again if it is lacking, verify.

resolve_date -> plan -> search -> judge_evidence -> answer -> verify -> (repair -> verify)
                          ^______________|
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from typing import TypedDict

from pydantic import BaseModel

from millesime.agent.calls import ask_json
from millesime.agent.common import (
    DEPTH,
    MODEL,
    PASSAGES,
    Articles,
    found_detail,
    hit_refs,
    passage_detail,
    resolve_date,
    versions_in,
)
from millesime.agent.flow import END, Branch, stream
from millesime.agent.lookup import clean_number, lookup
from millesime.agent.outcome import Outcome, StopReason, System
from millesime.agent.prompts import evidence as evidence_prompt
from millesime.agent.prompts import plan as plan_prompt
from millesime.agent.selection import Merged, Rankings, merge, select
from millesime.agent.trace import LimitReached, Trace
from millesime.answer.answerer import Drafted, draft
from millesime.answer.context import Passage
from millesime.answer.verifier import Violation, verify
from millesime.config import Settings
from millesime.dates import AsOf, DateUnreadable
from millesime.llm import LLM
from millesime.retrieval.hits import Retriever
from millesime.schema import Answer

MAX_CALLS = 8
COST_LIMIT_USD = 0.02
# Rounds of search: the first and two rewrites.
_MAX_SEARCHES = 3
# Queries and article numbers taken from one reply.
_MAX_QUERIES = 3
_MAX_ARTICLES = 5
# Thinking and reply share the budget.
_PLAN_TOKENS = 3_000
_EVIDENCE_TOKENS = 3_000

LACKING_REASON = "Les textes trouvés dans le corpus ne permettent pas de répondre à cette question."
UNVERIFIED_REASON = "Aucune réponse rédigée n'a passé la vérification sur le texte des articles."


class _Plan(BaseModel):
    queries: list[str]
    articles: list[str]


class _Evidence(BaseModel):
    sufficient: bool
    labels: list[str]
    articles: list[str]
    query: str


class State(TypedDict):
    question: str
    sample: int
    as_of: AsOf
    queries: tuple[str, ...]
    """To be searched in the next round; `articles` likewise."""
    articles: tuple[str, ...]
    rankings: Rankings
    looked_up: Merged
    searches: int
    tried: tuple[str, ...]
    """Queries searched so far."""
    marked: tuple[str, ...]
    """Versions the evidence judge kept, and those it saw in a lacking round and did not."""
    rejected: frozenset[str]
    judged: list[Passage]
    """What the evidence judge was last shown, and so what the draft is written from."""
    passages: list[Passage]
    sufficient: bool
    answer: Answer | None
    violations: tuple[Violation, ...]
    repaired: bool
    failed: bool


class _Update(TypedDict, total=False):
    as_of: AsOf
    queries: tuple[str, ...]
    articles: tuple[str, ...]
    rankings: Rankings
    looked_up: Merged
    searches: int
    tried: tuple[str, ...]
    marked: tuple[str, ...]
    rejected: frozenset[str]
    judged: list[Passage]
    passages: list[Passage]
    sufficient: bool
    answer: Answer | None
    violations: tuple[Violation, ...]
    repaired: bool
    failed: bool


@dataclass(frozen=True)
class _Config:
    retriever: Retriever
    store: Articles
    model: str
    today: date
    limit: int
    depth: int


class _Nodes:
    """The nodes of one run."""

    def __init__(self, config: _Config, trace: Trace) -> None:
        self._config = config
        self._trace = trace

    def resolve_date(self, state: State) -> _Update:
        as_of = resolve_date(state["question"], self._config.today, self._trace)
        if as_of.kind in ("point", "compare"):
            return {"as_of": as_of}
        # The answerer's fixed `ask` and `refuse`, without a call.
        drafted = draft(state["question"], as_of, (), self._trace.llm, model=self._config.model)
        return {"as_of": as_of, "answer": drafted.answer}

    def plan(self, state: State) -> _Update:
        question = state["question"]
        with self._trace.step("plan") as note:
            reply = ask_json(
                self._trace.llm,
                _Plan.model_validate_json,
                model=self._config.model,
                system=plan_prompt.SYSTEM,
                prompt=plan_prompt.user_prompt(question),
                schema=plan_prompt.SCHEMA,
                max_tokens=_PLAN_TOKENS,
                sample=state["sample"],
                stage="plan",
            )
            if reply is None:
                note.summary = "no usable reply"
                return {"failed": True}
            planned = [q.strip() for q in reply.queries[:_MAX_QUERIES] if q.strip()]
            queries = tuple(dict.fromkeys([question, *planned]))
            articles = _numbers(reply.articles)
            note.summary = f"{len(queries)} queries, {len(articles)} named article(s)"
            note.detail = {"queries": list(queries), "articles": list(articles)}
        return {"queries": queries, "articles": articles}

    def search(self, state: State) -> _Update:
        config = self._config
        dates = state["as_of"].dates
        with self._trace.step("search") as note:
            rankings = {on: list(state["rankings"].get(on, [])) for on in dates}
            looked_up = {on: list(state["looked_up"].get(on, [])) for on in dates}
            found: Merged = {on: [] for on in dates}
            for query in state["queries"]:
                for on in dates:
                    hits = config.retriever.search(query, on, config.depth)
                    rankings[on].append(hits)
                    found[on] += hits[: config.limit]
            absent: list[str] = []
            queries = [state["question"], *state["queries"]]
            for number in state["articles"]:
                for on in dates:
                    hits = lookup(config.store, number, on, queries)
                    looked_up[on] += hits
                    if not hits:
                        absent.append(f"{number} on {on.isoformat()}")
            note.summary = (
                f"searched {len(state['queries'])} query(ies) on {len(dates)} date(s), "
                f"looked up {len(state['articles'])} article(s)"
            )
            note.detail = {
                "queries": list(state["queries"]),
                "articles": list(state["articles"]),
                "not_in_force_or_unknown": list(absent),
                "found": found_detail(
                    {
                        on: list({h.version_id: h for h in hits}.values())
                        for on, hits in found.items()
                    }
                ),
            }
        return {
            "rankings": rankings,
            "looked_up": looked_up,
            "searches": state["searches"] + 1,
            "tried": (*state["tried"], *state["queries"]),
            "queries": (),
            "articles": (),
        }

    def judge_evidence(self, state: State) -> _Update:
        with self._trace.step("judge_evidence") as note:
            shown = select(
                merge(state["rankings"], state["looked_up"]),
                state["marked"],
                self._config.limit,
                self._config.store,
                rejected=state["rejected"],
            )
            reply = ask_json(
                self._trace.llm,
                _Evidence.model_validate_json,
                model=self._config.model,
                system=evidence_prompt.SYSTEM,
                prompt=evidence_prompt.user_prompt(
                    state["question"], state["as_of"].dates, shown, state["tried"]
                ),
                schema=evidence_prompt.SCHEMA,
                max_tokens=_EVIDENCE_TOKENS,
                sample=state["sample"],
                stage="evidence",
            )
            if reply is None:
                note.summary = "no usable reply"
                return {"failed": True}
            versions = {passage.label: passage.version_id for passage in shown}
            kept = [versions[label] for label in reply.labels if label in versions]
            marked = tuple(dict.fromkeys([*state["marked"], *kept]))
            note.detail = {"passages": passage_detail(shown), "reply": reply.model_dump()}
            if reply.sufficient:
                note.summary = "the passages are sufficient"
                return {"marked": marked, "judged": shown, "sufficient": True}
            rejected = state["rejected"] | {v for v in versions.values() if v not in marked}
            if state["searches"] >= _MAX_SEARCHES:
                note.summary = "still lacking after two rewrites: refuse"
                refusal = Answer(action="refuse", reason=LACKING_REASON)
                return {"marked": marked, "judged": shown, "answer": refusal}
            query = reply.query.strip()
            articles = _numbers(reply.articles)
            note.summary = f"lacking: search again for {query!r}, articles {list(articles)}"
        return {
            "marked": marked,
            "judged": shown,
            "rejected": rejected,
            "queries": (query,) if query else (),
            "articles": articles,
        }

    def answer(self, state: State) -> _Update:
        with self._trace.step("answer") as note:
            # Not selected again: a version set aside must not come back unjudged.
            shown = state["judged"]
            drafted = self._draft(state, shown)
            note.summary = drafted.failure or (drafted.answer.action if drafted.answer else "")
            note.detail = {"passages": passage_detail(shown)}
        return {"passages": shown, "answer": drafted.answer, "failed": drafted.answer is None}

    def verify(self, state: State) -> _Update:
        answer = state["answer"]
        assert answer is not None
        with self._trace.step("verify") as note:
            violations = tuple(
                verify(answer, state["as_of"], self._config.store, question=state["question"])
            )
            note.detail = {"violations": [v.model_dump(mode="json") for v in violations]}
            if not violations:
                note.summary = "no violation"
                return {"violations": ()}
            if not state["repaired"]:
                note.summary = f"{len(violations)} violation(s): one repair"
                return {"violations": violations}
            note.summary = f"{len(violations)} violation(s) after the repair: refuse"
        refusal = Answer(action="refuse", reason=UNVERIFIED_REASON)
        return {"violations": violations, "answer": refusal}

    def repair(self, state: State) -> _Update:
        with self._trace.step("repair") as note:
            drafted = self._draft(state, state["passages"], feedback=state["violations"])
            note.summary = drafted.failure or (drafted.answer.action if drafted.answer else "")
        return {"answer": drafted.answer, "failed": drafted.answer is None, "repaired": True}

    def _draft(
        self, state: State, shown: list[Passage], *, feedback: tuple[Violation, ...] = ()
    ) -> Drafted:
        return draft(
            state["question"],
            state["as_of"],
            shown,
            self._trace.llm,
            model=self._config.model,
            sample=state["sample"],
            feedback=feedback,
        )


def _numbers(references: list[str]) -> tuple[str, ...]:
    cleaned = (clean_number(reference) for reference in references)
    return tuple(dict.fromkeys(n for n in cleaned if n))[:_MAX_ARTICLES]


def _after_date(state: State) -> str:
    return END if state["answer"] else "plan"


def _after_plan(state: State) -> str:
    return END if state["failed"] else "search"


def _after_evidence(state: State) -> str:
    if state["failed"] or state["answer"]:
        return END
    return "answer" if state["sufficient"] else "search"


def _after_answer(state: State) -> str:
    return END if state["failed"] else "verify"


def _after_verify(state: State) -> str:
    # A refusal has replaced the answer once the repair is used up.
    return "repair" if state["violations"] and not state["repaired"] else END


class Agent:
    name = "agent"

    def __init__(self, config: _Config, llm: LLM, *, max_calls: int, cost_limit_usd: float) -> None:
        self._config = config
        self._llm = llm
        self._max_calls = max_calls
        self._cost_limit = round(cost_limit_usd * 1_000_000_000)

    def run(self, question: str, *, sample: int = 0) -> Outcome:
        trace = Trace(self._llm, max_calls=self._max_calls, cost_limit=self._cost_limit)
        state = State(
            question=question,
            sample=sample,
            as_of=AsOf(kind="missing", dates=(), evidence=(), confidence=0.0, source="parser"),
            queries=(),
            articles=(),
            rankings={},
            looked_up={},
            searches=0,
            tried=(),
            marked=(),
            rejected=frozenset(),
            judged=[],
            passages=[],
            sufficient=False,
            answer=None,
            violations=(),
            repaired=False,
            failed=False,
        )
        stopped_by: StopReason | None = "done"
        try:
            nodes = _Nodes(self._config, trace)
            for values in _run(nodes, state):
                state = values
        except LimitReached as limit:
            stopped_by = limit.reason
        except DateUnreadable:
            return trace.unread_date(question)
        if state["failed"]:
            stopped_by = None
        ranked = merge(state["rankings"], state["looked_up"])
        searched = versions_in(
            {on: [h for hits in lists for h in hits] for on, lists in state["rankings"].items()}
        )
        return trace.outcome(
            question,
            state["as_of"],
            # An answer still waiting for its verification is never shown.
            state["answer"] if stopped_by == "done" else None,
            stopped_by=stopped_by,
            violations=state["violations"],
            hits=hit_refs(state["passages"], ranked, searched),
        )


def _run(nodes: _Nodes, state: State) -> Iterator[State]:
    return stream(
        State,
        {
            "resolve_date": nodes.resolve_date,
            "plan": nodes.plan,
            "search": nodes.search,
            "judge_evidence": nodes.judge_evidence,
            "answer": nodes.answer,
            "verify": nodes.verify,
            "repair": nodes.repair,
        },
        {
            "resolve_date": Branch(_after_date, ("plan",)),
            "plan": Branch(_after_plan, ("search",)),
            "search": "judge_evidence",
            "judge_evidence": Branch(_after_evidence, ("search", "answer")),
            "answer": Branch(_after_answer, ("verify",)),
            "verify": Branch(_after_verify, ("repair",)),
            "repair": "verify",
        },
        "resolve_date",
        state,
    )


def agent(
    retriever: Retriever,
    store: Articles,
    llm: LLM,
    *,
    model: str = MODEL,
    today: date | None = None,
    passages: int = PASSAGES,
    depth: int = DEPTH,
    max_calls: int = MAX_CALLS,
    cost_limit_usd: float = COST_LIMIT_USD,
) -> System:
    today = today or Settings.load().today
    config = _Config(retriever, store, model, today, passages, depth)
    return Agent(config, llm, max_calls=max_calls, cost_limit_usd=cost_limit_usd)

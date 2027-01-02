"""The live backend with the real models. Importing it is cheap; building it loads them."""

import logging
import threading
from collections.abc import Callable
from datetime import date

import psycopg

from millesime import tracing
from millesime.api.backend import LiveBackend, OnStep
from millesime.api.budget import BudgetedTransport, DailyBudget
from millesime.api.models import Answered
from millesime.api.records import Packs, QuestionRecords
from millesime.api.settings import ApiSettings
from millesime.api.shipped import Choice, Shipped
from millesime.config import Settings
from millesime.index.spec import SPECS, EmbedderSpec
from millesime.llm import LLM, AnthropicTransport, RecordStore, SpendLedger, Transport
from millesime.retrieval.candidates import Connection, require_vectors
from millesime.retrieval.hits import Hit, Retriever
from millesime.retrieval.rerank import CrossEncoderReranker
from millesime.retrieval.traced import TracedReranker, trace_connection


def paid_llm(settings: Settings, daily: DailyBudget | None = None) -> LLM:
    """Fails at once without a key, not at the first question. `daily` is the server's limit.
    It records every reply on disk: for the server, only when `keep_replies` asks."""
    return LLM(
        mode="live",
        ledger=_ledger(settings),
        records=RecordStore(settings.local_dir / "records.sqlite", settings.recordings_dir),
        transport=_transport(settings, daily),
    )


def check_index(connection: Connection, embedder: str) -> None:
    """Ingest and indexing are separate steps, so a refresh can stop between them: every text
    must have its chunks and every chunk its vector, or a search would miss part of the law."""
    row = connection.execute(
        "SELECT count(*), (SELECT count(*) FROM chunk_version) FROM article_version v "
        "WHERE v.body_text ~ %s "
        "AND EXISTS (SELECT 1 FROM version_interval i WHERE i.version_id = v.version_id) "
        "AND NOT EXISTS (SELECT 1 FROM chunk_version c WHERE c.version_id = v.version_id)",
        [r"\S"],
    ).fetchone()
    unchunked, chunks = (0, 0) if row is None else (int(row[0]), int(row[1]))
    if unchunked or not chunks:
        raise ValueError(
            f"the index is incomplete: {unchunked} version(s) with text have no chunk. Build it "
            "with `make index`, after `make ingest` if the database is empty."
        )
    spec = SPECS.get(embedder) or EmbedderSpec(name=embedder, revision=None)
    require_vectors(connection, spec.key, embedder)


def retriever(settings: Settings, choice: Choice) -> Retriever:
    """The shipped arm. Ordinary search uses it too, as the published comparison did."""
    from millesime.index.embed import load_embedder
    from millesime.retrieval.arms import build

    embedder = load_embedder(choice.embedder)
    reranker = None
    if "rerank" in choice.retriever:
        reranker = CrossEncoderReranker(settings.local_dir)
        if tracing.enabled():
            reranker = TracedReranker(reranker)

    def over(connection: Connection) -> Retriever:
        if tracing.enabled():
            trace_connection(connection)
        return build(
            choice.retriever,
            connection,
            embedder=embedder,
            reranker=reranker,
            today=settings.today,
        )

    return _Reconnecting(settings.database_url, over)


class _Reconnecting:
    """The retriever's connection is kept for the life of the process, and a database restart
    ends it: a search that finds it lost is run once more on a new one. The models are kept.
    One search at a time, which the caller sees to."""

    def __init__(self, database_url: str, over: Callable[[Connection], Retriever]) -> None:
        self._database_url = database_url
        self._over = over
        self._connection, self._retriever = self._open()
        self.name = self._retriever.name
        self.requires_date = self._retriever.requires_date

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        try:
            return self._retriever.search(query, as_of, k)
        except psycopg.OperationalError:
            # A cancelled or failed query leaves the connection open: that is not retried.
            if not self._connection.closed:
                raise
        lost = self._connection
        self._connection, self._retriever = self._open()
        lost.close()
        return self._retriever.search(query, as_of, k)

    def _open(self) -> tuple[Connection, Retriever]:
        connection = psycopg.connect(self._database_url, autocommit=True)
        return connection, self._over(connection)


class _Backend(LiveBackend):
    """Each question under a root span; without tracing the spans do nothing."""

    def answer(
        self, question: str, today: date, *, on_step: OnStep, cancelled: threading.Event
    ) -> Answered:
        with tracing.question(self.shipped.choice.system):
            return super().answer(question, today, on_step=on_step, cancelled=cancelled)

    def current_text(self, question: str, today: date, *, cancelled: threading.Event) -> Answered:
        with tracing.question("current_text"):
            return super().current_text(question, today, cancelled=cancelled)


def live_backend(settings: Settings, api: ApiSettings, shipped: Shipped) -> LiveBackend:
    # Before any model is loaded.
    with psycopg.connect(settings.database_url, autocommit=True) as connection:
        check_index(connection, shipped.choice.embedder)
    budget = DailyBudget(settings.local_dir / "api_spend.sqlite", api.daily_usd)
    clients = _clients(settings, budget, keep=api.keep_replies)
    # Before the retriever, which is only traced when spans are exported.
    tracing.configure()
    search = retriever(settings, shipped.choice)
    return _Backend(settings.database_url, clients, search, shipped)


def _clients(settings: Settings, daily: DailyBudget, *, keep: bool) -> Callable[[], LLM]:
    """The model client of each question."""
    if keep:
        kept = paid_llm(settings, daily)
        return lambda: kept
    ledger, transport = _ledger(settings), _transport(settings, daily)
    _keep_requests_out_of_the_log()
    packs = Packs(settings.recordings_dir)
    return lambda: LLM(
        mode="live", ledger=ledger, records=QuestionRecords(packs), transport=transport
    )


def _keep_requests_out_of_the_log() -> None:
    """Under `ANTHROPIC_LOG=debug` the SDK logs the options of each request, question included.
    It reads the variable when first imported, so this comes after the transport is built. Its
    HTTP client logs request lines and headers, never a body."""
    logging.getLogger("anthropic").setLevel(logging.WARNING)


def _ledger(settings: Settings) -> SpendLedger:
    """Amounts only: no text of a request is stored in it."""
    return SpendLedger(settings.local_dir / "spend.sqlite")


def _transport(settings: Settings, daily: DailyBudget | None) -> Transport:
    transport = AnthropicTransport(settings.env_file)
    return transport if daily is None else BudgetedTransport(transport, daily)

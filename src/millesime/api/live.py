"""The live backend with the real models. Importing it is cheap; building it loads them."""

import psycopg

from millesime.api.backend import LiveBackend
from millesime.api.budget import BudgetedTransport, DailyBudget
from millesime.api.settings import ApiSettings
from millesime.api.shipped import Choice, Shipped
from millesime.config import Settings
from millesime.llm import LLM, AnthropicTransport, RecordStore, SpendLedger, Transport
from millesime.retrieval.hits import Retriever


def paid_llm(settings: Settings, daily: DailyBudget | None = None) -> LLM:
    """Fails at once without a key, not at the first question. `daily` is the server's limit."""
    transport: Transport = AnthropicTransport(settings.env_file)
    if daily is not None:
        transport = BudgetedTransport(transport, daily)
    return LLM(
        mode="live",
        ledger=SpendLedger(settings.local_dir / "spend.sqlite"),
        records=RecordStore(settings.local_dir / "records.sqlite", settings.recordings_dir),
        transport=transport,
    )


def retrievers(settings: Settings, choice: Choice) -> tuple[Retriever, Retriever]:
    """The shipped arm and `static-dense`, over one embedder."""
    from millesime.index.embed import load_embedder
    from millesime.retrieval.arms import build

    connection = psycopg.connect(settings.database_url, autocommit=True)
    embedder = load_embedder(choice.embedder)
    shipped = build(choice.retriever, connection, embedder=embedder, today=settings.today)
    static = build("static-dense", connection, embedder=embedder, today=settings.today)
    return shipped, static


def live_backend(settings: Settings, api: ApiSettings, shipped: Shipped) -> LiveBackend:
    budget = DailyBudget(settings.local_dir / "api_spend.sqlite", api.daily_usd)
    llm = paid_llm(settings, budget)
    retriever, static = retrievers(settings, shipped.choice)
    return LiveBackend(settings.database_url, llm, retriever, static, shipped)

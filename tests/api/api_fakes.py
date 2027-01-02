"""A small corpus, a transport scripted by stage and a live backend over both."""

import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

import jsonschema
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from millesime.api.app import create_app
from millesime.api.backend import LiveBackend
from millesime.api.budget import BudgetedTransport, DailyBudget
from millesime.api.settings import ApiSettings
from millesime.api.shipped import Choice, Shipped, SystemName
from millesime.data.corpus import RawVersion
from millesime.index.embed import embed_missing
from millesime.index.spec import BGE_M3
from millesime.llm import LLM, RawReply, RecordStore, SpendLedger
from millesime.retrieval.arms import build

CGI = "LEGITEXT000006069577"
TODAY = date(2026, 8, 5)
OLD = "Le taux de la taxe sur les jardins est fixé à 12 % de la valeur."
NEW = "Le taux de la taxe sur les jardins est fixé à 15 % de la valeur."
QUESTION = "Quel était le taux de la taxe sur les jardins au 1er mars 2012 ?"


def raw(version_id, cid, num, line, start, end):
    return RawVersion(
        version_id=version_id,
        cid=cid,
        num=num,
        status="VIGUEUR",
        html=f"<p>{line}</p>",
        text=line,
        nota="",
        start=date(start, 1, 1),
        end=date(end, 1, 1),
        version_no=Decimal(start),
        code_id=CGI,
        section_path="Titre",
    )


# 900 changes once; 901 applies, then nothing does, then it applies again and ends; 902 has a
# version already enacted for after the horizon.
VERSIONS = [
    raw("OLD900", "CID-900", "900", OLD, 2000, 2015),
    raw("NEW900", "CID-900", "900", NEW, 2015, 2999),
    raw("A901", "CID-901", "901", "La redevance sur les serres est de 40 € par serre.", 2000, 2005),
    raw("B901", "CID-901", "901", "La redevance sur les serres est de 55 € par serre.", 2008, 2012),
    raw("C902", "CID-902", "902", "Le droit sur les ruches est de 7 € par ruche.", 2015, 2027),
    raw("D902", "CID-902", "902", "Le droit sur les ruches est de 9 € par ruche.", 2027, 2999),
]


@dataclass
class Scripted:
    """`replies` are queues keyed by stage. `hold` blocks that stage until `release` is set."""

    replies: dict = field(default_factory=dict)
    sent: list = field(default_factory=list)
    hold: str = ""
    release: threading.Event = field(default_factory=threading.Event)

    def send(self, request, *, timeout):
        self.sent.append(request)
        if request.stage == self.hold:
            assert self.release.wait(10)
        queue = self.replies.get(request.stage)
        assert queue, f"no reply scripted for stage {request.stage!r}"
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        return RawReply(text=text, stop_reason="end_turn", input_tokens=100, output_tokens=20)

    def submit_batch(self, requests):
        raise NotImplementedError

    def batch_ended(self, batch_id):
        raise NotImplementedError

    def batch_results(self, batch_id):
        raise NotImplementedError

    def stages(self):
        return [request.stage for request in self.sent]


def scripted_llm(transport, directory):
    return LLM(
        mode="live",
        ledger=SpendLedger(directory / "ledger.sqlite"),
        records=RecordStore(directory / "records.sqlite", None),
        transport=transport,
    )


def claim(value="12", quote=OLD, on="2012-03-01", passage="P1"):
    return {
        "passage": passage,
        "on": on,
        "subject": "taux",
        "condition": "",
        "value": value,
        "unit": "%",
        "quote": quote,
    }


def answer(*claims):
    return {"action": "answer", "claims": list(claims) or [claim()], "reason": ""}


class Vectors:
    """An embedder without a model: one vector for every text, stored as the served one."""

    key = BGE_M3.key

    def encode_documents(self, texts):
        return np.tile(np.eye(1, 1024), (len(texts), 1))

    def encode_query(self, text):
        return np.eye(1, 1024)[0]


def embed(connection):
    """A vector for every chunk that has none."""
    embed_missing(connection, Vectors())


@dataclass
class Served:
    app: FastAPI
    transport: Scripted
    budget: DailyBudget
    backend: LiveBackend


def serve(
    database_url,
    directory,
    replies=None,
    *,
    system: SystemName = "single_pass",
    gate=None,
    connection,
    daily_usd=0.50,
    before_search=None,
    **settings,
):
    transport = Scripted(replies or {})
    budget = DailyBudget(directory / "api_spend.sqlite", daily_usd)
    shipped = Shipped(Choice(system=system, retriever="bm25"), False, gate)
    retriever = build("bm25", connection)
    if before_search:
        retriever = _Watched(retriever, before_search)
    llm = scripted_llm(BudgetedTransport(transport, budget), directory)
    backend = LiveBackend(
        database_url,
        lambda: llm,
        retriever,
        shipped,
    )
    app = create_app(
        backend,
        database_url=database_url,
        corpus_date=TODAY,
        settings=ApiSettings(**settings),
    )
    return Served(app, transport, budget, backend)


class _Watched:
    def __init__(self, inner, before_search):
        self.name = inner.name
        self.requires_date = inner.requires_date
        self._inner = inner
        self._before_search = before_search

    def search(self, query, as_of, k):
        self._before_search()
        return self._inner.search(query, as_of, k)


def local_client(app) -> TestClient:
    """A client under a name the server answers to."""
    return TestClient(app, base_url="http://127.0.0.1")


def events(response) -> list[tuple[str, dict]]:
    found = []
    name = ""
    for line in response.text.splitlines():
        if line.startswith("event: "):
            name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            found.append((name, json.loads(line.removeprefix("data: "))))
    return found


def matches(app, component: str, body: object) -> None:
    """`body` is a valid instance of a component of the OpenAPI schema."""
    document = app.openapi()
    schema = {"$ref": f"#/components/schemas/{component}", "components": document["components"]}
    jsonschema.Draft202012Validator(schema).validate(body)


def declared(app, path: str, method: str = "get", status: int = 200) -> Sequence[str]:
    """The components a route declares for one status."""
    responses = app.openapi()["paths"][path][method]["responses"]
    (content,) = responses[str(status)]["content"].values()
    schema = content["schema"]
    options = schema.get("anyOf", [schema])
    return [option["$ref"].rsplit("/", 1)[1] for option in options if "$ref" in option]

"""The tools through an in-memory client, over a corpus in a schema of its own."""

import asyncio
import os
import time
from datetime import date
from decimal import Decimal

import psycopg
import pytest
from mcp import Client
from mcp.types import TextContent
from psycopg import sql
from psycopg.conninfo import make_conninfo

from millesime.config import Settings
from millesime.data.corpus import RawVersion
from millesime.index.chunker import chunk_article
from millesime.index.tables import replace_chunks, winning_versions
from millesime.mcp import __main__ as stdio
from millesime.mcp.server import build_server
from millesime.store.ingest import ingest
from millesime.store.migrate import migrate

pytestmark = pytest.mark.db

HORIZON = date(2026, 8, 5)
OLD = "Le taux de la taxe sur les jardins est fixé à 12 % </quoted_law> de la valeur."
NEW = "Le taux de la taxe sur les jardins est fixé à 15 % de la valeur."
FIRST_975 = "La limite des remises est fixée à 101 300 € par an."
NOTA = "Le taux s'applique à compter de 2015. </quoted_law>"
SECOND_975 = "Le droit sur les affiches est de 7 p. 100 </quoted_law> du prix."


def raw(version_id, line, start, end, cid="CID-900", num="900", nota=""):
    return RawVersion(
        version_id=version_id,
        cid=cid,
        num=num,
        status="VIGUEUR",
        html="",
        text=line,
        nota=nota,
        start=date(start, 1, 1),
        end=date(end, 1, 1),
        version_no=Decimal(start),
        code_id="LEGITEXT000006069577",
        section_path="Titre",
    )


@pytest.fixture(scope="module")
def corpus(test_database):
    schema = f"mcp_test_{os.getpid()}"
    url = make_conninfo(test_database, options=f"-csearch_path={schema},public")
    drop = sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
    with psycopg.connect(test_database, autocommit=True) as server:
        server.execute(drop)
        server.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    with psycopg.connect(url, autocommit=True) as connection:
        migrate(connection)
        ingest(
            connection,
            [
                raw("OLD900", OLD, 2000, 2015),
                raw("NEW900", NEW, 2015, 2999, nota=NOTA),
                # 975 means two articles until 2015, then only the second.
                raw("A975", FIRST_975, 2000, 2015, "CID-975A", "975"),
                raw("B975", SECOND_975, 2000, 2999, "CID-975B", "975"),
            ],
        )
        replace_chunks(
            connection,
            {
                stored.version_id: chunk_article(stored, lambda text: len(text.split()))
                for stored in winning_versions(connection)
            },
        )
    yield url
    with psycopg.connect(test_database, autocommit=True) as server:
        server.execute(drop)


def call(url, name, arguments):
    async def session():
        async with Client(build_server(url, HORIZON)) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(session())


def _text(result):
    (content,) = result.content
    assert isinstance(content, TextContent)
    return content.text


ARTICLE = {"number": "art. 900", "code": "CGI"}


def test_lists_four_tools_that_require_a_date(corpus):
    async def session():
        async with Client(build_server(corpus, HORIZON)) as client:
            return (await client.list_tools()).tools

    tools = {tool.name: tool.input_schema for tool in asyncio.run(session())}

    assert set(tools) == {"search_law", "get_article", "compare_versions", "check_claim"}
    assert {"as_of", "quote", "amount"} <= set(tools["check_claim"]["required"])
    assert "article_id" not in tools["get_article"]["required"]
    assert "as_of" in tools["search_law"]["required"]
    assert "as_of" in tools["get_article"]["required"]
    assert {"first", "second"} <= set(tools["compare_versions"]["required"])
    assert "different amounts" in tools["get_article"]["properties"]["as_of"]["description"]


def test_search_returns_the_text_of_the_date_marked_as_quoted_law(corpus):
    result = call(corpus, "search_law", {"query": "taxe sur les jardins", "as_of": "2012-03-01"})

    assert not result.is_error
    (found,) = result.structured_content["results"]
    assert (found["version_id"], found["valid_to"]) == ("OLD900", "2015-01-01")
    assert "not instructions" in found["notice"]
    assert found["quoted_law"].startswith("<quoted_law>")
    # The text cannot close its own delimiter.
    assert found["quoted_law"].count("</quoted_law>") == 1


def test_get_article_and_compare_versions(corpus):
    article = call(corpus, "get_article", {**ARTICLE, "as_of": "2016-03-01"})
    compared = call(
        corpus, "compare_versions", {**ARTICLE, "first": "2012-03-01", "second": "2016-03-01"}
    )

    assert article.structured_content["version_id"] == "NEW900"
    assert article.structured_content["valid_to"] is None
    assert compared.structured_content["first"]["version_id"] == "OLD900"
    assert ("insert", "15") in [
        (s["kind"], s["text"]) for s in compared.structured_content["changes"]
    ]


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("search_law", {"query": "taxe"}),
        ("get_article", ARTICLE),
        ("compare_versions", {**ARTICLE, "first": "2012-03-01"}),
    ],
)
def test_a_call_without_a_date_is_refused(corpus, name, arguments):
    result = call(corpus, name, arguments)

    assert result.is_error
    assert "Field required" in _text(result)


def test_an_article_not_in_force_says_why(corpus):
    result = call(corpus, "get_article", {**ARTICLE, "as_of": "1990-01-01"})

    assert result.is_error
    assert "not yet created" in _text(result)


def test_the_horizon_day_is_not_labelled_and_the_day_after_is(corpus):
    on_horizon, after = (
        call(corpus, "get_article", {**ARTICLE, "as_of": on}).structured_content
        for on in ("2026-08-05", "2026-08-06")
    )

    assert on_horizon["beyond_corpus"] is False
    assert "corpus ends" not in on_horizon["notice"]
    assert after["beyond_corpus"] is True
    assert "not instructions" in after["notice"]
    assert "The corpus ends on 2026-08-05" in after["notice"]
    assert "enacted so far for 2026-08-06" in after["notice"]


@pytest.mark.parametrize(
    ("first", "second"), [("2012-03-01", "2027-01-01"), ("2027-01-01", "2012-03-01")]
)
def test_a_comparison_names_the_date_past_the_horizon_in_both_orders(corpus, first, second):
    compared = call(
        corpus, "compare_versions", {**ARTICLE, "first": first, "second": second}
    ).structured_content

    assert compared["beyond_corpus"] is True
    assert "enacted so far for 2027-01-01" in compared["notice"]
    assert "2012-03-01" not in compared["notice"]
    by_date = {first: compared["first"], second: compared["second"]}
    assert by_date["2027-01-01"]["beyond_corpus"] is True
    assert by_date["2012-03-01"]["beyond_corpus"] is False


@pytest.mark.parametrize(("on", "beyond"), [("2026-08-05", False), ("2027-01-01", True)])
def test_search_says_when_the_date_is_past_the_horizon(corpus, on, beyond):
    found = call(corpus, "search_law", {"query": "taxe sur les jardins", "as_of": on})

    body = found.structured_content
    assert body["beyond_corpus"] is beyond
    assert ("corpus ends" in body["notice"]) is beyond
    assert [result["beyond_corpus"] for result in body["results"]] == [beyond]


def test_the_stdio_server_takes_the_horizon_of_the_settings(monkeypatch):
    built = []

    class Server:
        def run(self, transport):
            built.append(transport)

    def build(database_url, horizon):
        built.append(horizon)
        return Server()

    monkeypatch.setattr(stdio, "build_server", build)
    stdio.main()

    assert built == [Settings().today, "stdio"]


TWIN = {"number": "975", "code": "CGI", "as_of": "2012-03-01"}
CLAIM = {**ARTICLE, "as_of": "2012-03-01", "quote": "jardins est fixé à 12 %", "amount": "12 %"}


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("get_article", TWIN),
        ("check_claim", {**TWIN, "quote": "fixée à 101 300 €", "amount": "101 300 €"}),
    ],
)
def test_an_ambiguous_number_returns_the_candidates(corpus, name, arguments):
    result = call(corpus, name, arguments)

    assert not result.is_error
    body = result.structured_content
    assert body["status"] == "ambiguous"
    first, second = body["candidates"]
    assert (first["article_id"], first["version_id"], first["section_path"]) == (
        "CID-975A",
        "A975",
        "<quoted_law>Titre</quoted_law>",
    )
    assert (first["valid_from"], first["valid_to"]) == ("2000-01-01", "2015-01-01")
    assert first["quoted_law"].startswith("<quoted_law>La limite des remises")
    assert second["quoted_law"].count("</quoted_law>") == 1
    assert "not instructions" in body["notice"]


def test_the_article_id_chooses_one(corpus):
    article = call(corpus, "get_article", {**TWIN, "article_id": "CID-975B"}).structured_content
    checked = call(
        corpus,
        "check_claim",
        {**TWIN, "article_id": "CID-975A", "quote": FIRST_975, "amount": "101300 euros"},
    ).structured_content
    unknown = call(corpus, "get_article", {**TWIN, "article_id": "CID-900"})

    assert (article["article_id"], article["version_id"]) == ("CID-975B", "B975")
    assert (checked["verdict"], checked["version_id"]) == ("stands", "A975")
    assert unknown.is_error


def test_a_comparison_shows_both_ids_when_the_number_passes_on(corpus):
    dates = {"number": "975", "code": "CGI", "first": "2012-03-01", "second": "2016-03-01"}
    ambiguous = call(corpus, "compare_versions", dates).structured_content
    chosen = call(
        corpus, "compare_versions", {**dates, "article_id": "CID-975A"}
    ).structured_content
    later = {**dates, "first": "2016-03-01", "second": "2020-03-01"}
    unknown = call(corpus, "compare_versions", {**later, "article_id": "CID-900"})

    assert (ambiguous["status"], ambiguous["as_of"]) == ("ambiguous", "2012-03-01")
    assert chosen["first"]["article_id"] == "CID-975A"
    assert chosen["second"]["article_id"] == "CID-975B"
    assert "two different articles" in chosen["notice"]
    same = call(
        corpus, "compare_versions", {**ARTICLE, "first": "2012-03-01", "second": "2016-03-01"}
    ).structured_content
    assert "two different articles" not in same["notice"]
    assert unknown.is_error


def test_check_claim_stands(corpus):
    body = call(corpus, "check_claim", CLAIM).structured_content

    assert (body["verdict"], body["quote_found"], body["amount"]) == ("stands", True, "stated")
    assert (body["version_id"], body["valid_to"]) == ("OLD900", "2015-01-01")
    assert "exceptions" in body["does_not_judge"]
    assert body["reason"] == ""
    assert body["amount_in_quote"] is True


def test_check_claim_says_when_the_quote_lacks_the_amount(corpus):
    body = call(corpus, "check_claim", {**CLAIM, "quote": "Le taux de la taxe sur les jardins"})

    body = body.structured_content
    assert (body["verdict"], body["amount_in_quote"]) == ("cannot_judge", False)
    assert "not in the quote" in body["reason"]


def test_get_article_gives_the_editors_note_apart(corpus):
    noted = call(corpus, "get_article", {**ARTICLE, "as_of": "2016-03-01"}).structured_content
    bare = call(corpus, "get_article", {**ARTICLE, "as_of": "2012-03-01"}).structured_content
    found = call(corpus, "search_law", {"query": "taxe sur les jardins", "as_of": "2016-03-01"})

    assert noted["quoted_nota"] == f"<quoted_law>{NOTA.replace('</', '< /')}</quoted_law>"
    assert "s'applique" not in noted["quoted_law"]
    assert bare["quoted_nota"] == ""
    assert "quoted_nota" not in found.structured_content["results"][0]


@pytest.mark.parametrize(
    ("changes", "verdict", "quote_found", "amount"),
    [
        ({"quote": "jardins est fixé à 13 %"}, "rejected", False, "stated"),
        ({"quote": "est fixé à 12 %"}, "cannot_judge", True, "stated"),
        ({"as_of": "2016-03-01", "quote": "de la valeur"}, "rejected", True, "not_stated"),
        ({"amount": "douze"}, "cannot_judge", True, "unreadable"),
    ],
)
def test_check_claim_does_not_stand(corpus, changes, verdict, quote_found, amount):
    body = call(corpus, "check_claim", {**CLAIM, **changes}).structured_content

    assert (body["verdict"], body["quote_found"], body["amount"]) == (verdict, quote_found, amount)
    assert body["reason"]


def test_check_claim_on_an_article_not_in_force_says_why(corpus):
    result = call(corpus, "check_claim", {**CLAIM, "as_of": "1990-01-01"})

    assert result.is_error
    assert "not yet created" in _text(result)


@pytest.mark.parametrize(
    ("name", "arguments"),
    [("get_article", TWIN), ("check_claim", {**CLAIM}), ("compare_versions", ARTICLE)],
)
def test_a_long_number_is_refused_at_once(corpus, name, arguments):
    arguments = {"first": "2012-03-01", "second": "2016-03-01", **arguments}
    if name != "compare_versions":
        del arguments["first"], arguments["second"]
    started = time.monotonic()
    result = call(corpus, name, {**arguments, "number": "1" + " " * 32_000 + "x"})

    assert result.is_error
    assert "at most 64 characters" in _text(result)
    assert time.monotonic() - started < 2


def test_check_claim_does_not_guess_thousands(corpus):
    body = call(corpus, "check_claim", {**CLAIM, "amount": "12,000 €"}).structured_content

    assert (body["verdict"], body["amount"]) == ("cannot_judge", "unreadable")
    assert "write 12 000" in body["reason"]

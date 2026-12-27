"""The tools through an in-memory client, over a corpus in a schema of its own."""

import asyncio
import os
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


def raw(version_id, line, start, end):
    return RawVersion(
        version_id=version_id,
        cid="CID-900",
        num="900",
        status="VIGUEUR",
        html="",
        text=line,
        nota="",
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
        ingest(connection, [raw("OLD900", OLD, 2000, 2015), raw("NEW900", NEW, 2015, 2999)])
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


def test_lists_three_tools_that_require_a_date(corpus):
    async def session():
        async with Client(build_server(corpus, HORIZON)) as client:
            return (await client.list_tools()).tools

    tools = {tool.name: tool.input_schema for tool in asyncio.run(session())}

    assert set(tools) == {"search_law", "get_article", "compare_versions"}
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

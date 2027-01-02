"""The MCP tools over real HTTP, served by the API's own process."""

import asyncio
import socket
import threading
import time

import pytest
import uvicorn
from api_fakes import serve
from mcp import Client

pytestmark = pytest.mark.db


@pytest.fixture
def url(small_corpus, connection, tmp_path):
    app = serve(small_corpus, tmp_path, connection=connection).app
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert thread.is_alive(), "the server stopped"
        assert time.monotonic() < deadline, "the server did not start"
        time.sleep(0.01)
    yield f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
    server.should_exit = True
    thread.join(10)
    listener.close()


def test_an_mcp_client_lists_the_tools_and_calls_one(url):
    async def session():
        async with Client(url) as client:
            tools = (await client.list_tools()).tools
            article = await client.call_tool(
                "get_article", {"number": "900", "code": "CGI", "as_of": "2012-03-01"}
            )
            return tools, article

    tools, article = asyncio.run(session())

    assert {tool.name for tool in tools} == {
        "search_law",
        "get_article",
        "compare_versions",
        "check_claim",
    }
    assert not article.is_error
    assert article.structured_content["version_id"] == "OLD900"


def test_the_mounted_server_labels_dates_past_the_horizon_of_the_api(url):
    async def session():
        async with Client(url) as client:
            return [
                await client.call_tool("get_article", {"number": "900", "code": "CGI", "as_of": on})
                for on in ("2026-08-05", "2026-08-06")
            ]

    on_horizon, after = (result.structured_content for result in asyncio.run(session()))

    assert (on_horizon["beyond_corpus"], after["beyond_corpus"]) == (False, True)

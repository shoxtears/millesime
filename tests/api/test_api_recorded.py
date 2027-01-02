import json
import os
import subprocess
import sys

import pytest
from api_fakes import (
    NEW,
    QUESTION,
    TODAY,
    Scripted,
    answer,
    claim,
    events,
    local_client,
    matches,
    scripted_llm,
)

from millesime.api.app import create_app
from millesime.api.recorded import RecordedBackend
from millesime.api.settings import ApiSettings
from millesime.api.shipped import Choice, Shipped, load_shipped
from millesime.demo.questions import Asked, Cited, DemoQuestion, expand
from millesime.demo.record import projected, record
from millesime.demo.recordings import load_recordings
from millesime.retrieval.arms import build
from millesime.store.query import Store

pytestmark = pytest.mark.db

SHIPPED = Shipped(Choice(retriever="bm25"), False, None)
CURRENT = answer(claim(value="15", quote=NEW, on="2026-08-05"))


def settings():
    from millesime.config import Settings

    return Settings(today=TODAY)


@pytest.fixture
def recorded(connection, tmp_path):
    """One question recorded with a scripted model, then served without any."""
    transport = Scripted({"answer": [answer(), CURRENT]})
    path = tmp_path / "recorded.json"
    asked = [Asked(id="garden", on=TODAY.replace(year=2012), question=QUESTION)]
    bm25 = build("bm25", connection)
    record(
        asked,
        SHIPPED,
        bm25,
        Store(connection),
        scripted_llm(transport, tmp_path),
        settings(),
        path,
    )
    return path


def serve(small_corpus, path, shipped=SHIPPED):
    backend = RecordedBackend(small_corpus, load_recordings(path), shipped)
    return create_app(backend, database_url=small_corpus, corpus_date=TODAY, settings=ApiSettings())


def ask(app, question=QUESTION):
    return events(local_client(app).post("/ask", json={"question": question}))


def test_replays_the_steps_and_the_verified_answer(small_corpus, recorded):
    app = serve(small_corpus, recorded)

    # Spacing, case and the question mark do not matter.
    stream = ask(app, "  quel était le taux de la taxe sur les jardins au 1er mars 2012")

    assert [data["node"] for name, data in stream if name == "step"] == [
        "resolve_date",
        "search",
        "answer",
    ]
    final = stream[-1][1]
    matches(app, "Answered", final)
    assert (final["action"], final["recorded"]) == ("answer", True)
    assert final["claims"][0]["version_id"] == "OLD900"
    current = local_client(app).post("/static-answer", json={"question": QUESTION}).json()
    matches(app, "Answered", current)
    assert current["claims"][0]["value"] == "15"
    assert current["claims"][0]["standing"] == [
        {
            "date": "2012-03-01",
            "result": "not_stated",
            "version_id": "OLD900",
            "valid_from": "2000-01-01",
            "valid_to": "2015-01-01",
        }
    ]
    assert final["claims"][0]["standing"] == []


def test_a_recorded_quote_the_database_does_not_hold_is_not_shown(small_corpus, recorded):
    content = recorded.read_text().replace("fixé à 12 %", "fixé à 13 %").replace('"12"', '"13"')
    recorded.write_text(content)

    final = ask(serve(small_corpus, recorded))[-1][1]

    assert (final["action"], final["claims"]) == ("refuse", [])
    assert final["decision"]["withheld_by"] == "verifier"


def test_recordings_of_another_system_are_not_replayed(small_corpus, recorded):
    agent = Shipped(Choice(system="agent", retriever="bm25"), True, None)

    assert ask(serve(small_corpus, recorded, agent))[-1][1]["action"] == "not_recorded"


def test_recordings_that_name_no_configuration_are_not_replayed(small_corpus, recorded):
    content = json.loads(recorded.read_text())
    del content["configuration"]
    recorded.write_text(json.dumps(content))

    assert ask(serve(small_corpus, recorded))[-1][1]["action"] == "not_recorded"


def test_without_a_recording_the_law_of_the_date_is_shown(small_corpus, tmp_path):
    app = serve(small_corpus, tmp_path / "none.json")

    final = ask(app)[-1][1]

    matches(app, "Answered", final)
    assert final["action"] == "not_recorded"
    assert "recorded mode" in final["message"]
    assert final["dates"] == ["2012-03-01"]
    assert "OLD900" in [p["version_id"] for p in final["passages"]]
    assert "NEW900" not in [p["version_id"] for p in final["passages"]]
    current = local_client(app).post("/static-answer", json={"question": QUESTION}).json()
    assert "NEW900" in [p["version_id"] for p in current["passages"]]


def test_without_a_date_no_passage_is_guessed(small_corpus, tmp_path):
    final = ask(serve(small_corpus, tmp_path / "none.json"), "Quel taux sur les jardins ?")[-1][1]

    assert (final["passages"], final["dates"]) == ([], [])
    assert "No usable date" in final["message"]


def test_serves_without_a_key_or_a_model_library(small_corpus, recorded):
    """A fresh process, as `make api` starts one."""
    code = """
import sys
from fastapi.testclient import TestClient
from millesime.api.__main__ import build_app
from millesime.api.settings import ApiSettings
from millesime.config import Settings

app = build_app(Settings.load(), ApiSettings.load())
client = TestClient(app, base_url="http://127.0.0.1")
assert client.get("/health").json()["mode"] == "recorded"
for question in (sys.argv[1], "Quel taux au 1er mars 2012 ?"):
    assert "event: answer" in client.post("/ask", json={"question": question}).text
    assert client.post("/static-answer", json={"question": question}).status_code == 200
print([m for m in ("torch", "sentence_transformers", "anthropic") if m in sys.modules])
"""
    environment = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"} | {
        "MILLESIME_DATABASE_URL": small_corpus,
        "MILLESIME_ENV_FILE": str(recorded.parent / "no-env"),
        "MILLESIME_API_RECORDINGS": str(recorded),
        "MILLESIME_API_REPORTS": str(recorded.parent),
    }
    done = subprocess.run(
        [sys.executable, "-c", code, QUESTION],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_shipped_is_what_the_reports_say(tmp_path):
    assert load_shipped(tmp_path).choice.system == "single_pass"
    assert load_shipped(tmp_path).gate is None


def test_a_demo_question_is_asked_on_each_date_its_article_changes(connection):
    question = DemoQuestion(
        id="g", question="Au {date} ?", english="When?", article=Cited(number="900", code="CGI")
    )

    asked = expand([question], Store(connection), TODAY)

    assert [(a.id, a.question) for a in asked] == [
        ("g@2000-01-01", "Au 1er janvier 2000 ?"),
        ("g@2015-01-01", "Au 1er janvier 2015 ?"),
    ]


def test_projects_the_cost_of_recording_without_a_call(connection):
    asked = [Asked(id="garden", on=TODAY.replace(year=2012), question=QUESTION)]

    lines = projected(asked, SHIPPED, build("bm25", connection), Store(connection), settings())

    assert [name for name, _ in lines] == ["single_pass, 1 sample(s)", "current text only"]
    assert all(0 < p.expected_nanousd <= p.bound_nanousd for _, p in lines)

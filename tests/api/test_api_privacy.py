"""A question can hold somebody's income or family: the live server keeps neither it nor the
replies, unless a developer asks it to."""

import logging
import threading

import pytest
from api_fakes import TODAY, Scripted, answer, claim, embed
from langsmith.utils import tracing_is_enabled
from test_api_ask import GATE

from millesime.api.live import live_backend
from millesime.api.settings import ApiSettings
from millesime.api.shipped import Choice, Shipped
from millesime.config import Settings
from millesime.retrieval.arms import build

pytestmark = pytest.mark.db

# The parser cannot read the second date expression, so the model is asked.
QUESTION = (
    "Je gagne QUESTIONSECRETE. Quel était le taux de la taxe sur les jardins "
    "le 1er mars 2012, l'année suivante ?"
)
DATES = {
    "operation": "the tax",
    "mentions": [
        {
            "words": "1er mars 2012",
            "role": "day_of_the_operation_asked_about",
            "counted_from": -1,
        }
    ],
}


def reply():
    return answer(claim() | {"condition": "REPONSESECRETE"})


@pytest.fixture
def indexed(small_corpus, connection):
    embed(connection)
    return small_corpus


@pytest.fixture
def make(indexed, connection, tmp_path, monkeypatch):
    def build_backend(answers, *, transport=None, **api):
        scripted = Scripted(answers)
        monkeypatch.setattr(
            "millesime.api.live.AnthropicTransport", transport or (lambda env_file: scripted)
        )
        retriever = build("bm25", connection)
        monkeypatch.setattr(
            "millesime.api.live.retrievers", lambda settings, choice: (retriever, retriever)
        )
        settings = Settings().model_copy(
            update={
                "local_dir": tmp_path,
                "recordings_dir": tmp_path / "recordings",
                "database_url": indexed,
            }
        )
        shipped = Shipped(Choice(retriever="bm25"), False, GATE)
        return live_backend(settings, ApiSettings(mode="live", **api), shipped), scripted

    return build_backend


def ask(backend):
    return backend.answer(QUESTION, TODAY, on_step=lambda *_: None, cancelled=threading.Event())


def held(directory, word):
    return [p.name for p in directory.rglob("*") if p.is_file() and word in p.read_bytes()]


def replies(times=1):
    return {"dates": [DATES] * times, "answer": [reply()] * 2 * times}


def test_neither_the_question_nor_a_reply_reaches_the_disk(make, tmp_path):
    backend, transport = make(replies())

    answered = ask(backend)

    assert answered.action == "answer"
    # One reading of the date serves both samples.
    assert transport.stages() == ["dates", "answer", "answer"]
    assert held(tmp_path, b"QUESTIONSECRETE") == []
    assert held(tmp_path, b"REPONSESECRETE") == []
    # What was spent is still on record, as amounts.
    assert (tmp_path / "spend.sqlite").is_file()
    assert (tmp_path / "api_spend.sqlite").is_file()


def test_two_questions_share_no_reply(make):
    backend, transport = make(replies(times=2))

    ask(backend)
    again = ask(backend)

    assert transport.stages() == ["dates", "answer", "answer"] * 2
    assert again.replayed is False


def test_keeping_the_replies_is_asked_for(make, tmp_path):
    backend, _ = make(replies(), keep_replies=True)

    ask(backend)

    assert held(tmp_path, b"QUESTIONSECRETE")
    assert held(tmp_path, b"REPONSESECRETE")


def test_a_run_is_not_traced_to_an_outside_service(make, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:1")
    backend, transport = make(replies())
    traced = []
    send = transport.send

    def watched(request, *, timeout):
        traced.append(bool(tracing_is_enabled()))
        return send(request, timeout=timeout)

    monkeypatch.setattr(transport, "send", watched)

    ask(backend)

    assert traced == [False, False, False]


@pytest.mark.parametrize("keep", [False, True])
def test_the_sdk_logs_no_question_unless_replies_are_kept(make, monkeypatch, caplog, keep):
    caplog.set_level(logging.DEBUG)
    logger = logging.getLogger("anthropic")
    before = logger.level
    sent = []

    def sdk(env_file):
        # What importing the SDK under ANTHROPIC_LOG=debug does, and what it then logs.
        logger.setLevel(logging.DEBUG)

        class Logging(Scripted):
            def send(self, request, *, timeout):
                logging.getLogger("anthropic._base_client").debug(
                    "Request options: %s", request.prompt
                )
                sent.append(request)
                return super().send(request, timeout=timeout)

        return Logging(replies())

    try:
        backend, _ = make(replies(), transport=sdk, keep_replies=keep)

        ask(backend)
    finally:
        logger.setLevel(before)

    assert sent
    assert ("QUESTIONSECRETE" in caplog.text) is keep


def test_the_setting_is_read_from_the_environment(monkeypatch):
    assert ApiSettings.load().keep_replies is False
    monkeypatch.setenv("MILLESIME_API_KEEP_REPLIES", "1")

    assert ApiSettings.load().keep_replies is True

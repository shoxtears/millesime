import json

import pytest
from api_fakes import TODAY, declared, local_client, matches, serve

from millesime.agent.outcome import Outcome
from millesime.api.shipped import Choice, Shipped
from millesime.dates.models import AsOf
from millesime.demo.recordings import Recorded, Recordings, save_recordings

pytestmark = pytest.mark.db


def outcome(question):
    missing = AsOf(kind="missing", dates=(), evidence=(), confidence=0.0, source="parser")
    return Outcome(
        question=question,
        as_of=missing,
        answer=None,
        violations=(),
        hits=(),
        steps=(),
        cost_nanousd=0,
        latency_ms=0,
        stopped_by=None,
    )


def write_questions(path):
    question = {
        "id": "garden",
        "question": "Quel taux au {date} ?",
        "english": "What rate?",
        "note": "Ask about the income year.",
        "article": {"number": "900", "code": "CGI"},
        "dates": ["2012-03-01", "2016-03-01"],
    }
    path.write_text(json.dumps({"questions": [question]}))


def write_recording(path, system):
    text = "Quel taux au 1er mars 2012 ?"
    entry = Recorded(
        id="garden@2012-03-01",
        question=text,
        today=TODAY,
        shipped=outcome(text),
        second=None,
        current_text=outcome(text),
    )
    made_by = Shipped(Choice(system=system, retriever="bm25"), False, None).digest
    save_recordings(Recordings(configuration=made_by, entries=(entry,)), path)


@pytest.mark.parametrize(("system", "recorded"), [("single_pass", True), ("agent", False)])
def test_lists_the_prepared_questions_and_which_are_recorded(
    small_corpus, connection, tmp_path, system, recorded
):
    write_questions(tmp_path / "questions.json")
    write_recording(tmp_path / "recorded.json", system)
    served = serve(
        small_corpus,
        tmp_path,
        connection=connection,
        questions=tmp_path / "questions.json",
        recordings=tmp_path / "recorded.json",
    )

    response = local_client(served.app).get("/questions")

    matches(served.app, declared(served.app, "/questions")[0], response.json())
    assert response.json() == {
        "questions": [
            {
                "id": "garden",
                "text": "Quel taux au {date} ?",
                "english": "What rate?",
                "note": "Ask about the income year.",
                "dates": [
                    {
                        "date": "2012-03-01",
                        "text": "Quel taux au 1er mars 2012 ?",
                        "recorded": recorded,
                    },
                    {
                        "date": "2016-03-01",
                        "text": "Quel taux au 1er mars 2016 ?",
                        "recorded": False,
                    },
                ],
            }
        ]
    }


def test_no_question_file_means_no_question(small_corpus, connection, tmp_path):
    served = serve(
        small_corpus, tmp_path, connection=connection, questions=tmp_path / "absent.json"
    )

    assert local_client(served.app).get("/questions").json() == {"questions": []}

"""Save what the recorded server answers, for the static copy of the page.

    uv run python web/scripts/snapshot.py web/snapshot

Needs the database of `make up ingest`, no BM25 index: every prepared question has a recording,
and only a question without one searches. No model is called. The figures of the page's result line
are read from reports/results.json.
"""

import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from millesime.api.__main__ import build_app
from millesime.api.law import Timeline
from millesime.api.models import Answered, Questions
from millesime.api.settings import ApiSettings
from millesime.config import Settings
from millesime.quantities import find_quantities

_SAFE = re.compile(r"[A-Za-z0-9_-]+")
_RESULTS = Path(__file__).parents[2] / "reports" / "results.json"


def main() -> None:
    target = Path(sys.argv[1])
    results = _results(_RESULTS)
    _empty(target)
    # The defaults, whatever the environment says: recorded mode, so that nothing can be paid.
    app = build_app(Settings.load(), ApiSettings())
    with TestClient(app, base_url="http://127.0.0.1") as client:
        _save(target / "health.json", _reply(client, "health"))
        _save(target / "results.json", results)
        questions = _reply(client, "questions")
        _save(target / "questions.json", questions)
        cids: set[str] = set()
        prepared = Questions.model_validate(questions).questions
        if not prepared:
            raise SystemExit("there is no prepared question")
        for question in prepared:
            for asked in question.dates:
                name = f"{question.id}_{asked.date.isoformat()}"
                if not asked.recorded:
                    raise SystemExit(f"{name} is not recorded: run `make demo-record`")
                steps, answer = _ask(client, asked.text)
                current = client.post("/static-answer", json={"question": asked.text})
                current.raise_for_status()
                for reply in (answer, current.json()):
                    found = Answered.model_validate(reply)
                    if not found.recorded:
                        raise SystemExit(f"{name}: the server did not replay a recording")
                    cids.update(claim.cid for claim in found.claims)
                run = {"steps": steps, "answer": answer, "current": current.json()}
                _save(target / "runs" / f"{name}.json", run)
        for cid in sorted(cids):
            _save_article(client, target / "articles" / _safe(cid), cid)
    print(f"snapshot: {len(prepared)} questions, {len(cids)} articles in {target}")


def _results(report: Path) -> dict[str, int]:
    """The questions about amounts that changed, and the whole percent of them each system
    gets right."""
    figures = json.loads(report.read_text(encoding="utf-8")).get("figures", {})
    percents: dict[str, int] = {}
    counted: set[int] = set()
    for system in ("millesime", "current_text"):
        name = f"comparison.test.{system}.right"
        figure = figures.get(name) or {}
        count, n = figure.get("count"), figure.get("n")
        if not isinstance(count, int) or not isinstance(n, int) or n <= 0:
            raise SystemExit(f"{report} holds no count and n for the figure {name}")
        percents[system] = round(100 * count / n)
        counted.add(n)
    if len(counted) != 1:
        raise SystemExit(f"{report}: the two figures count different questions: {sorted(counted)}")
    return {"n": counted.pop(), **percents}


def _empty(target: Path) -> None:
    """Remove an earlier snapshot, and nothing that is not one."""
    if target.is_dir() and any(target.iterdir()):
        if not (target / "health.json").is_file():
            raise SystemExit(f"{target} is not empty and holds no snapshot")
        shutil.rmtree(target)


def _reply(client: TestClient, path: str, **params: str) -> dict[str, Any]:
    response = client.get(f"/{path}", params=params)
    response.raise_for_status()
    return response.json()


def _ask(client: TestClient, question: str) -> tuple[list[Any], Any]:
    response = client.post("/ask", json={"question": question})
    response.raise_for_status()
    steps: list[Any] = []
    for block in response.text.replace("\r\n", "\n").split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.split("\n"):
            key, _, value = line.partition(":")
            fields[key] = fields.get(key, "") + value.removeprefix(" ")
        if fields.get("event") == "step":
            steps.append(json.loads(fields["data"]))
        elif fields.get("event") == "answer":
            return steps, json.loads(fields["data"])
        elif fields.get("event") == "error":
            raise SystemExit(f"the run failed: {fields['data']}")
    raise SystemExit("the run ended without an answer")


def _save_article(client: TestClient, folder: Path, cid: str) -> None:
    """The timeline, and each period's article with the places of its amounts, which the
    page needs to compare two versions."""
    timeline = _reply(client, f"articles/{cid}/timeline")
    _save(folder / "timeline.json", timeline)
    for period in Timeline.model_validate(timeline).periods:
        on = period.valid_from.isoformat()
        article = _reply(client, f"articles/{cid}", as_of=on)
        amounts = [[q.start, q.end] for q in find_quantities(article["text"])]
        _save(folder / f"{_safe(on)}.json", {**article, "amounts": amounts})


def _safe(name: str) -> str:
    if not _SAFE.fullmatch(name):
        raise SystemExit(f"{name!r} cannot name a file")
    return name


def _save(path: Path, content: object) -> None:
    _safe(path.stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

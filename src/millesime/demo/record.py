"""Record the demo answers: `python -m millesime.demo.record [--dry-run]`.

Each question of `demo/questions.json`, on each of its dates, goes to the shipped system and
to the current text only, both over the shipped retriever. Paid calls; a second run replays what
was already answered. It starts only when what the server would run is what was evaluated.
`--dry-run` sends nothing and projects the cost, with BM25 passages standing in for those of
the shipped retriever.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import psycopg

from millesime.agent import agent, single_pass
from millesime.agent.current_text import CurrentText
from millesime.agent.evaluate import Projection, projection
from millesime.api.settings import ApiSettings
from millesime.api.shipped import Shipped, load_shipped, not_evaluated
from millesime.config import Settings
from millesime.demo.questions import QUESTIONS_FILE, Asked, expand, load_questions
from millesime.demo.recordings import Recorded, Recordings, save_recordings
from millesime.llm import LLM
from millesime.retrieval.arms import build
from millesime.retrieval.hits import Retriever
from millesime.schema import BenchCase, GoldQuestion
from millesime.store.query import Store


def record(
    asked: Sequence[Asked],
    shipped: Shipped,
    retriever: Retriever,
    store: Store,
    llm: LLM,
    settings: Settings,
    out: Path,
) -> Recordings:
    """An unfinished run is kept beside `out`, which is replaced only by a whole one."""
    today = settings.today
    build_system = agent if shipped.choice.system == "agent" else single_pass
    system = build_system(retriever, store, llm, today=today)
    current = CurrentText(retriever, store, llm, today=today)
    entries: list[Recorded] = []
    recordings = Recordings(system=shipped.choice.system, configuration=shipped.digest)
    unfinished = out.with_name(f"{out.name}.part")
    for item in asked:
        first = system.run(item.question)
        second = None
        if shipped.gate and first.answer and first.answer.action == "answer":
            second = system.run(item.question, sample=1)
        entries.append(
            Recorded(
                id=item.id,
                question=item.question,
                today=today,
                shipped=first,
                second=second,
                current_text=current.run(item.question),
            )
        )
        recordings = recordings.model_copy(update={"entries": tuple(entries)})
        save_recordings(recordings, unfinished)
        print(f"{len(entries)}/{len(asked)} {item.id}", flush=True)
    save_recordings(recordings, out)
    unfinished.unlink(missing_ok=True)
    return recordings


def projected(
    asked: Sequence[Asked], shipped: Shipped, retriever: Retriever, store: Store, settings: Settings
) -> list[tuple[str, Projection]]:
    cases = [
        BenchCase(
            case_id=item.id,
            category="dateless",
            cid=None,
            questions=(
                GoldQuestion(
                    question_id=item.id, prompt=item.question, action="ask", propositions=()
                ),
            ),
            notes={},
        )
        for item in asked
    ]
    name = shipped.choice.system
    samples = 2 if shipped.gate else 1
    one = projection(name, cases, retriever, store, today=settings.today)
    first = one.model_copy(
        update={
            "expected_nanousd": samples * one.expected_nanousd,
            "bound_nanousd": samples * one.bound_nanousd,
        }
    )
    current = projection("single_pass", cases, retriever, store, today=settings.today)
    return [(f"{name}, {samples} sample(s)", first), ("current text only", current)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="project the cost, send nothing")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    arguments = parser.parse_args()
    settings, api = Settings.load(), ApiSettings.load()
    shipped = load_shipped(api.reports)
    connection = psycopg.connect(settings.database_url, autocommit=True)
    store = Store(connection)
    asked = expand(load_questions(arguments.questions), store, settings.today)
    if arguments.dry_run:
        lines = projected(asked, shipped, build("bm25", connection), store, settings)
        print(f"{len(asked)} question(s), counting each date")
        for name, line in lines:
            print(
                f"{name}: about {line.expected_nanousd / 1e9:.3f} USD, at most "
                f"{line.bound_nanousd / 1e9:.3f} USD"
            )
        return
    if problem := not_evaluated(shipped, api.reports):
        raise SystemExit(f"nothing recorded: {problem}")
    from millesime.api.live import paid_llm, retriever

    llm = paid_llm(settings)
    search = retriever(settings, shipped.choice)
    record(asked, shipped, search, store, llm, settings, api.recordings)


if __name__ == "__main__":
    main()

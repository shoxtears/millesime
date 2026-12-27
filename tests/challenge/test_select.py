import json
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal

from millesime.challenge.select import (
    Corpus,
    candidates_path,
    changes_of,
    pool_of,
    select,
    used_in_training,
)
from millesime.config import Settings
from millesime.data.corpus import RawVersion

CGI = "LEGITEXT000006069577"


def version(
    cid: str,
    text: str,
    number: int = 1,
    start: date = date(2005, 1, 1),
    end: date = date(2999, 1, 1),
) -> RawVersion:
    return RawVersion(
        version_id=f"{cid}-{number}",
        cid=cid,
        num=cid.removeprefix("a"),
        status="VIGUEUR",
        html=f"<p>{text}</p>",
        text=text,
        nota="",
        start=start,
        end=end,
        version_no=Decimal(number),
        code_id=CGI,
        section_path="",
    )


def rule(subject: str, amount: str) -> str:
    return f"Le droit frappant les actes de {subject} au greffe est fixé à {amount} net."


def changed(cid: str, subject: str) -> list[RawVersion]:
    return [
        version(cid, rule(subject, "3 %"), 1, date(2005, 1, 1), date(2010, 3, 1)),
        version(cid, rule(subject, "4 %"), 2, date(2010, 3, 1)),
    ]


def exception(cid: str, subject: str) -> RawVersion:
    text = (
        f"La taxe sur les {subject} est de 150 euros. "
        f"Toutefois, elle est réduite à 100 euros pour les anciens {subject}."
    )
    return version(cid, text)


def test_only_ids_are_read_from_the_training_pairs(tmp_path):
    path = tmp_path / "pairs.jsonl"
    pair = {"cid": "a1", "question": "?", "negatives": [{"cid": "a2", "text": "t"}]}
    path.write_text(json.dumps(pair) + "\n" + json.dumps({"cid": "a3", "negatives": []}) + "\n")

    assert used_in_training(path) == {"a1", "a2", "a3"}


def test_the_pool_is_free_training_articles_in_force_since_2000():
    ended = version("a4", "Texte.", start=date(1990, 1, 1), end=date(1999, 1, 1))
    corpus = Corpus([version(c, "Texte.") for c in ("a1", "a2", "a3")] + [ended])
    splits = {"a1": "train", "a2": "train", "a3": "test", "a4": "train"}

    assert pool_of(corpus, splits, {"a2"}) == {"a1"}


def test_a_boundary_takes_the_first_or_last_day_of_a_version():
    corpus = Corpus(changed("a1", "vente de navires"))

    chosen, _ = select(corpus, {"a1": "train"}, set())
    (found,) = [c for c in chosen if c.kind == "boundary"]

    assert (found.target, found.date) in (
        ("a1-1", date(2010, 2, 28)),
        ("a1-2", date(2010, 3, 1)),
    )
    assert changes_of(corpus, {"a1"})["a1"][0].old.value == "3"


def test_a_near_copy_of_a_closed_article_is_left_out():
    corpus = Corpus(
        [exception("a1", "bateaux de plaisance"), exception("a2", "bateaux de plaisance")]
    )

    chosen, dropped = select(corpus, {"a1": "train", "a2": "dev"}, set())

    assert not chosen
    assert dropped["exception: near_copy_of_closed_or_used"] == 1


def test_an_article_serves_one_candidate_and_the_parts_share_none():
    texts = [
        "Le droit de port des navires est de 150 euros. Toutefois, un chalutier paie 90 euros.",
        "La redevance annuelle vaut 60 euros par fût. Par dérogation, elle est de 20 euros.",
        "Chaque permis coûte 40 euros à son titulaire. Il est réduit à 15 euros après la retraite.",
        "L'amende encourue s'élève à 750 euros. Elle est portée à 900 euros en cas de récidive.",
    ]
    corpus = Corpus([version(f"a{n}", text) for n, text in enumerate(texts, 1)])
    splits = {f"a{n}": "train" for n in range(1, 5)}

    chosen, _ = select(corpus, splits, set())

    assert Counter(c.cid for c in chosen) == Counter({f"a{n}": 1 for n in range(1, 5)})
    assert Counter(c.part for c in chosen) == {"dev": 2, "eval": 2}
    assert select(corpus, splits, set())[0] == chosen


def test_a_repealed_article_is_asked_about_after_it_ended():
    text = "La redevance sur les jeux de boules est de 12 euros."
    ended = version("a1", text, end=date(2015, 1, 1))

    chosen, _ = select(Corpus([ended]), {"a1": "train"}, set())

    (found,) = chosen
    assert found.repealed
    assert date(2015, 1, 1) <= found.date <= date(2015, 1, 1) + timedelta(days=730)


def test_a_repealed_text_that_moved_elsewhere_is_left_out():
    text = "La redevance sur les jeux de boules est de 12 euros, payable à la mairie chaque année."
    moved = [
        version("a1", text, end=date(2015, 1, 1)),
        version("a2", text, start=date(2015, 1, 1)),
    ]

    chosen, _ = select(Corpus(moved), {"a1": "train"}, set())

    assert not chosen


def test_the_candidates_stay_out_of_the_tracked_tree():
    settings = Settings.load()

    assert candidates_path(settings).is_relative_to(settings.local_dir)

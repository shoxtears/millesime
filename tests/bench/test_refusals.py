from datetime import date
from decimal import Decimal

import pytest

from millesime.bench.refusals import (
    OUTSIDE_TOPICS,
    ArticleIndex,
    outside_cases,
    plan_refusals,
)
from millesime.bench.splits import SplitRow
from millesime.config import Settings
from millesime.data.corpus import RawVersion, load_versions

CGI = "LEGITEXT000006069577"
FREEZE = date(2026, 8, 5)
SEED = "1" * 40


def body(word: str) -> str:
    return " ".join(f"{word}{n}" for n in range(40))


def version(
    cid: str,
    num: str,
    text: str,
    start: date,
    end: date = date(2999, 1, 1),
    number: int = 1,
) -> RawVersion:
    return RawVersion(
        version_id=f"{cid}-{number}",
        cid=cid,
        num=num,
        status="VIGUEUR",
        html=f"<p>{text}</p>",
        text=text,
        nota="",
        start=start,
        end=end,
        version_no=Decimal(number),
        code_id=CGI,
        section_path="Livre premier > Impôt",
    )


def row(cid: str, num: str, rank: int = 1) -> SplitRow:
    return SplitRow(cid=cid, num=num, code_id=CGI, split="dev", category="refusal", rank=rank)


VERSIONS = [
    # Created late.
    version("late", "10", body("late"), date(2001, 1, 1)),
    # Repealed.
    version("gone", "20", body("gone"), date(1975, 1, 1), date(2000, 1, 1)),
    # Repealed, but the text goes on under another number.
    version("moved", "30", body("moved"), date(1975, 1, 1), date(2000, 1, 1)),
    version("target", "31", body("moved") + " in fine", date(2000, 1, 1)),
    # Not in force for a while, but another cid carries the number then.
    version("first", "40", body("first"), date(1975, 1, 1), date(2000, 1, 1)),
    version("second", "40", body("second"), date(2000, 1, 1)),
]


def index() -> ArticleIndex:
    return ArticleIndex(VERSIONS)


def test_refused_article_is_not_in_force() -> None:
    rows = [row("late", "10", 1), row("gone", "20", 2), row("moved", "30", 3)]

    for seed in range(20):
        draws = plan_refusals(rows, index(), str(seed))
        for cid, draw in draws.items():
            num = next(r.num for r in rows if r.cid == cid)
            assert not index().in_force(CGI, num, draw.on)
            if draw.kind == "a":
                assert not index().lives_on(CGI, num, draw.on)


def test_kind_a_dates_stay_in_the_window_and_c_dates_precede_the_corpus() -> None:
    rows = [row("late", "10", 1), row("gone", "20", 2)]

    for seed in range(20):
        draws = plan_refusals(rows, index(), str(seed))
        for cid, draw in draws.items():
            if draw.kind == "a":
                assert date(1979, 7, 16) <= draw.on <= FREEZE
            else:
                assert cid == "gone"
                assert draw.on < date(1975, 1, 1)


def test_an_article_created_late_cannot_serve_kind_c() -> None:
    assert plan_refusals([row("late", "10")], index(), SEED)["late"].kind == "a"


def test_kinds_are_balanced() -> None:
    versions = [
        version(f"g{n}", f"{100 + n}", body(f"g{n}x"), date(1975, 1, 1), date(2000, 1, 1))
        for n in range(6)
    ]
    rows = [row(f"g{n}", f"{100 + n}", n + 1) for n in range(6)]

    kinds = [d.kind for d in plan_refusals(rows, ArticleIndex(versions), SEED).values()]

    assert sorted(kinds) == ["a", "a", "a", "c", "c", "c"]


def test_text_that_lives_on_does_not_serve_kind_a() -> None:
    draws = plan_refusals([row("moved", "30")], index(), SEED)

    assert draws["moved"].kind == "c"


def test_a_number_carried_by_another_cid_is_in_force() -> None:
    assert index().in_force(CGI, "40", date(2010, 1, 1))
    draws = plan_refusals([row("first", "40")], index(), SEED)

    assert draws["first"].kind == "c"


@pytest.mark.parametrize(
    ("cid", "num", "drawn", "served"),
    [
        ("gone", "20", "a", "a"),
        ("gone", "20", "c", "c"),
        ("late", "10", "c", None),
        ("moved", "30", "a", None),
    ],
)
def test_a_row_serves_only_the_kind_it_was_drawn_for(
    cid: str, num: str, drawn: str, served: str | None
) -> None:
    drawn_row = row(cid, num).model_copy(update={"refusal_kind": drawn})

    draw = plan_refusals([drawn_row], index(), SEED).get(cid)

    assert (draw.kind if draw else None) == served


def test_outside_topics_are_many_and_distinct() -> None:
    assert len(OUTSIDE_TOPICS) == len(set(OUTSIDE_TOPICS)) >= 90


def test_outside_cases_of_two_splits_share_no_topic() -> None:
    weights = {"dev": 8, "calibration": 10, "test": 26}
    pools = [outside_cases(split, weights, SEED) for split in weights]

    topics = [case.topic for pool in pools for case in pool]
    assert len(topics) == len(set(topics)) == len(OUTSIDE_TOPICS)
    assert all(len(pool) >= weights[split] for pool, split in zip(pools, weights, strict=True))
    assert [case.rank for case in pools[0]] == list(range(1, len(pools[0]) + 1))
    assert all(date(1979, 7, 16) <= case.on <= FREEZE for case in pools[0])
    assert pools[0] == outside_cases("dev", weights, SEED)


def test_a_hole_between_two_versions_is_not_a_repeal() -> None:
    versions = [
        version("holed", "50", body("holed"), date(1975, 1, 1), date(1980, 1, 11)),
        version("holed", "50", body("holed"), date(1981, 3, 21), number=2),
    ]
    holed = row("holed", "50").model_copy(update={"refusal_kind": "a"})

    for seed in range(20):
        assert plan_refusals([holed], ArticleIndex(versions), str(seed)) == {}


def test_the_kind_of_the_split_table_is_followed() -> None:
    gone = row("gone", "20")

    for kind in ("a", "c"):
        planned = gone.model_copy(update={"refusal_kind": kind})
        assert plan_refusals([planned], index(), SEED)["gone"].kind == kind
    unservable = row("late", "10").model_copy(update={"refusal_kind": "c"})
    assert plan_refusals([unservable], index(), SEED) == {}


@pytest.mark.corpus
def test_cgi_1394_is_never_refused_inside_its_hole() -> None:
    versions = [v for v in load_versions(Settings.load().data_dir) if v.code_id == CGI]
    found = ArticleIndex(versions)
    cid = next(v.cid for v in versions if v.num == "1394")
    article = row(cid, "1394").model_copy(update={"refusal_kind": "a"})

    for seed in range(40):
        draw = plan_refusals([article], found, str(seed)).get(cid)
        assert draw is None or not date(1980, 1, 11) <= draw.on < date(1981, 3, 21)

from datetime import date

from answer_fakes import FakeHit

from millesime.answer.context import passages

FIRST, SECOND = date(2012, 1, 1), date(2017, 1, 1)


def hits(prefix: str, count: int) -> list[FakeHit]:
    return [FakeHit(f"{prefix}{i}", text=f"texte {prefix}{i}") for i in range(count)]


def test_one_date_keeps_rank_order_up_to_the_limit():
    found = passages({FIRST: hits("a", 5)}, limit=3)

    assert [(p.label, p.version_id, p.in_force) for p in found] == [
        ("P1", "a0", (FIRST,)),
        ("P2", "a1", (FIRST,)),
        ("P3", "a2", (FIRST,)),
    ]
    assert (found[0].num, found[0].code, found[0].text) == ("900", "CGI", "texte a0")


def test_comparison_keeps_half_of_the_limit_for_each_date():
    found = passages({FIRST: hits("a", 10), SECOND: hits("b", 10)}, limit=6)

    assert [p.version_id for p in found] == ["a0", "b0", "a1", "b1", "a2", "b2"]


def test_a_shared_version_appears_once_and_does_not_use_up_a_share():
    shared = FakeHit("s", text="texte s")
    found = passages(
        {FIRST: [shared, *hits("a", 5)], SECOND: [shared, *hits("b", 5)]},
        limit=4,
    )

    assert [p.version_id for p in found] == ["s", "b0", "a0", "b1"]
    assert found[0].in_force == (FIRST, SECOND)
    assert all(sum(on in p.in_force for p in found) >= 2 for on in (FIRST, SECOND))


def test_a_date_with_few_hits_leaves_room_to_the_other():
    found = passages({FIRST: hits("a", 1), SECOND: hits("b", 10)}, limit=4)

    assert [p.version_id for p in found] == ["a0", "b0", "b1", "b2"]


def test_different_chunks_of_one_version_are_both_kept():
    found = passages(
        {FIRST: [FakeHit("s", text="début")], SECOND: [FakeHit("s", text="fin")]}, limit=4
    )

    assert [p.text for p in found] == ["début\nfin"]

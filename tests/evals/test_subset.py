from millesime.evals.subset import first_cases
from millesime.schema import BenchCase


def case(group, rank):
    outside = group == "outside_corpus"
    # model_construct: the selection reads no question, so none is built.
    return BenchCase.model_construct(
        case_id=f"test-{group}-{rank:04d}",
        category="refusal" if outside else group,
        cid=None,
        notes={"refusal_kind": "b"} if outside else {},
    )


def test_shares_follow_the_categories_and_each_takes_its_lowest_ranks():
    cases = [case("dateless", r) for r in (9, 2, 5, 1)]
    cases += [case("explicit_twin", r) for r in (8, 3, 4, 6)]

    assert first_cases(cases, 4) == [
        "test-explicit_twin-0003",
        "test-explicit_twin-0004",
        "test-dateless-0001",
        "test-dateless-0002",
    ]


def test_a_tie_of_remainders_goes_to_the_earlier_category_of_the_protocol():
    cases = [case("outside_corpus", 1), case("refusal", 2), case("comparison", 3)]

    assert first_cases(cases, 2) == ["test-comparison-0003", "test-refusal-0002"]


def test_a_split_smaller_than_the_size_is_taken_whole():
    assert len(first_cases([case("dateless", 1)], 150)) == 1

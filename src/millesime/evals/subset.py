"""The cases of a split that a smaller run takes: PREREG section 5, the larger model.

"The first N cases in rank order, spread over the categories in proportion." The runner and
the report both select through `first_cases`, so that they cannot disagree.
"""

from collections.abc import Sequence

from millesime.bench.splits import apportion
from millesime.schema import BenchCase

# The protocol's order of categories; a tie of remainders goes to the earlier one.
_ORDER = (
    "explicit_twin",
    "implicit_date",
    "comparison",
    "refusal",
    "outside_corpus",
    "dateless",
)


def first_cases(cases: Sequence[BenchCase], size: int) -> list[str]:
    """`size` case ids, or all of them: shares by largest remainder, lowest ranks first."""
    groups: dict[str, list[str]] = {name: [] for name in _ORDER}
    for case in sorted(cases, key=_rank):
        outside = case.notes.get("refusal_kind") == "b"
        groups["outside_corpus" if outside else case.category].append(case.case_id)
    counts = apportion(min(size, len(cases)), [len(ids) for ids in groups.values()])
    return [
        case_id
        for ids, count in zip(groups.values(), counts, strict=True)
        for case_id in ids[:count]
    ]


def _rank(case: BenchCase) -> int:
    """A case id ends with the rank of its article: `test-refusal-0007`."""
    return int(case.case_id.rsplit("-", 1)[1])

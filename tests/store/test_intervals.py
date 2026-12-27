from collections import defaultdict
from collections.abc import Iterable
from datetime import date, timedelta
from decimal import Decimal
from itertools import pairwise

import pytest
from hypothesis import given
from hypothesis import strategies as st

from millesime.config import Settings
from millesime.data.corpus import RawVersion, load_versions
from millesime.store.intervals import Interval, quarantine_reason, resolve_intervals

FOREVER = date(2999, 1, 1)
NOT_FIXED = date(2222, 2, 22)


def raw(
    version_id: str,
    start: date,
    end: date,
    *,
    version_no: str = "1.0",
    status: str = "MODIFIE",
    cid: str = "A",
) -> RawVersion:
    return RawVersion(
        version_id=version_id,
        cid=cid,
        num="1",
        status=status,
        html="",
        text="",
        nota="",
        start=start,
        end=end,
        version_no=Decimal(version_no),
        code_id="C",
        section_path="",
    )


def merged(spans: Iterable[tuple[date, date | None]]) -> list[tuple[date, date]]:
    result: list[tuple[date, date]] = []
    for start, end in sorted((start, end or date.max) for start, end in spans):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def raw_span(version: RawVersion) -> tuple[date, date | None]:
    return version.start, None if version.end in (FOREVER, NOT_FIXED) else version.end


def test_the_first_matching_quarantine_reason_wins():
    day = date(2000, 1, 1)
    later = date(2001, 1, 1)

    assert quarantine_reason(raw("v", day, day, status="MODIFIE_MORT_NE")) == (
        "empty_or_inverted_interval"
    )
    assert quarantine_reason(raw("v", NOT_FIXED, FOREVER, status="MODIFIE_MORT_NE")) == (
        "never_took_effect"
    )
    assert quarantine_reason(raw("v", NOT_FIXED, FOREVER)) == "start_not_fixed"
    assert quarantine_reason(raw("v", day, later)) is None


def test_day_of_change_is_the_start_of_the_new_interval():
    change = date(2010, 1, 1)

    intervals = resolve_intervals(
        [raw("old", date(2000, 1, 1), change), raw("new", change, FOREVER)]
    )

    assert intervals == [
        Interval("A", "old", date(2000, 1, 1), change),
        Interval("A", "new", change, None),
    ]


@pytest.mark.parametrize(
    ("low", "high"),
    [
        (("z", "9.0"), ("a", "11.0")),
        (("a", "1.0"), ("b", "1.0")),
    ],
)
def test_same_start_is_decided_by_version_number_then_identifier(low, high):
    span = (date(2000, 1, 1), NOT_FIXED)

    intervals = resolve_intervals(
        [raw(low[0], *span, version_no=low[1]), raw(high[0], *span, version_no=high[1])]
    )

    assert intervals == [Interval("A", high[0], date(2000, 1, 1), None)]


def test_an_overridden_version_returns_and_gaps_stay_open():
    intervals = resolve_intervals(
        [
            raw("long", date(2000, 1, 1), date(2010, 1, 1)),
            raw("patch", date(2002, 1, 1), date(2003, 1, 1)),
            raw("after_gap", date(2012, 1, 1), FOREVER),
        ]
    )

    assert intervals == [
        Interval("A", "long", date(2000, 1, 1), date(2002, 1, 1)),
        Interval("A", "patch", date(2002, 1, 1), date(2003, 1, 1)),
        Interval("A", "long", date(2003, 1, 1), date(2010, 1, 1)),
        Interval("A", "after_gap", date(2012, 1, 1), None),
    ]


dates = st.dates(date(2000, 1, 1), date(2000, 2, 1))
spans = st.tuples(dates, st.one_of(dates, st.just(FOREVER), st.just(NOT_FIXED)))


@given(st.lists(st.tuples(spans, st.integers(1, 3), st.sampled_from("AB")), max_size=12))
def test_intervals_partition_the_union_and_name_active_winners(drawn):
    versions = [
        raw(f"v{index}", start, end, version_no=str(number), cid=cid)
        for index, ((start, end), number, cid) in enumerate(drawn)
    ]
    eligible = {v.version_id: v for v in versions if v.end > v.start}

    intervals = resolve_intervals(versions)

    for cid in "AB":
        own = [interval for interval in intervals if interval.cid == cid]
        for interval in own:
            assert interval.valid_to is None or interval.valid_from < interval.valid_to
        for left, right in pairwise(own):
            assert left.valid_to is not None
            assert left.valid_to <= right.valid_from
            if left.valid_to == right.valid_from:
                assert left.version_id != right.version_id
        assert merged((i.valid_from, i.valid_to) for i in own) == merged(
            raw_span(v) for v in eligible.values() if v.cid == cid
        )
    for interval in intervals:
        winner = eligible[interval.version_id]
        start, end = raw_span(winner)
        assert winner.cid == interval.cid
        assert start <= interval.valid_from
        assert (interval.valid_to or date.max) <= (end or date.max)
        last_day = (interval.valid_to or date.max) - timedelta(days=1)
        assert interval.valid_from <= last_day


@pytest.mark.corpus
def test_coverage_equals_union_of_raw_intervals():
    versions = load_versions(Settings.load().data_dir)
    raw_spans: defaultdict[str, list[tuple[date, date | None]]] = defaultdict(list)
    for version in versions:
        if quarantine_reason(version) is None:
            raw_spans[version.cid].append(raw_span(version))
    resolved: defaultdict[str, list[tuple[date, date | None]]] = defaultdict(list)
    for interval in resolve_intervals(versions):
        resolved[interval.cid].append((interval.valid_from, interval.valid_to))

    assert resolved.keys() == raw_spans.keys()
    for cid, expected in raw_spans.items():
        assert merged(resolved[cid]) == merged(expected), cid

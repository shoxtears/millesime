"""Turn the published version periods into at most one version per article and day.

Upstream periods overlap, contain empty or inverted ones and use far-future dates as markers,
so they cannot be queried as they are.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from itertools import pairwise

from millesime.data.corpus import RawVersion

_NO_END = date(2999, 1, 1)
_NOT_FIXED = date(2222, 2, 22)
# Stands for an unbounded upper end while sweeping, so that ends can be compared.
_OPEN = date.max


@dataclass(frozen=True, slots=True)
class Interval:
    """`version_id` applies from `valid_from` up to, but not on, `valid_to`."""

    cid: str
    version_id: str
    valid_from: date
    valid_to: date | None


def quarantine_reason(version: RawVersion) -> str | None:
    """Why a row can never be the applicable law, or None. The first matching rule wins."""
    if version.end <= version.start:
        return "empty_or_inverted_interval"
    if version.status == "MODIFIE_MORT_NE":
        return "never_took_effect"
    if version.start == _NOT_FIXED:
        return "start_not_fixed"
    return None


def resolve_intervals(versions: Sequence[RawVersion]) -> list[Interval]:
    """Intervals ordered by article then date; quarantined rows are ignored.

    Where several versions are active, the latest start wins, then the highest version number,
    then the highest identifier. Days without any active version stay uncovered.
    """
    articles: defaultdict[str, list[RawVersion]] = defaultdict(list)
    for version in versions:
        if quarantine_reason(version) is None:
            articles[version.cid].append(version)
    return [
        interval for cid in sorted(articles) for interval in _resolve_article(cid, articles[cid])
    ]


def _resolve_article(cid: str, versions: list[RawVersion]) -> list[Interval]:
    boundaries = sorted({day for version in versions for day in (version.start, _end(version))})
    segments: list[tuple[str, date, date]] = []
    for start, end in pairwise(boundaries):
        active = [v for v in versions if v.start <= start and _end(v) >= end]
        if not active:
            continue
        winner = max(active, key=lambda v: (v.start, v.version_no, v.version_id)).version_id
        if segments and segments[-1][0] == winner and segments[-1][2] == start:
            segments[-1] = (winner, segments[-1][1], end)
        else:
            segments.append((winner, start, end))
    return [
        Interval(cid, version_id, start, None if end == _OPEN else end)
        for version_id, start, end in segments
    ]


def _end(version: RawVersion) -> date:
    return _OPEN if version.end in (_NO_END, _NOT_FIXED) else version.end

"""Near-copies of text, with the measure the splits use: shared 5-word sequences."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable

SHINGLE = 5
NEAR_COPY = 0.6
# An article of a few words would otherwise mark every chunk that holds its boilerplate.
_SMALLEST_TEXT = 10

Shingles = frozenset[tuple[str, ...]]


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def shingles(text: str, size: int = SHINGLE) -> Shingles:
    found = words(text)
    return frozenset(tuple(found[i : i + size]) for i in range(len(found) - size + 1))


def share(first: Shingles, second: Shingles) -> float:
    """Of the shingles of the shorter text, how many the other one has."""
    shorter = min(len(first), len(second))
    return len(first & second) / shorter if shorter else 0.0


class NearIndex:
    """Finds whether a text is largely part of one of the indexed articles."""

    def __init__(self, texts: Iterable[tuple[str, str]]) -> None:
        """`texts` are (article, text); the texts of one article count together."""
        self._articles: defaultdict[tuple[str, ...], set[str]] = defaultdict(set)
        for cid, text in texts:
            for shingle in shingles(text):
                self._articles[shingle].add(cid)
        self._sizes = Counter(cid for cids in self._articles.values() for cid in cids)

    def holds(self, text: str) -> bool:
        own = shingles(text)
        shared = Counter(cid for shingle in own for cid in self._articles.get(shingle, ()))
        return any(
            count >= NEAR_COPY * min(len(own), max(self._sizes[cid], _SMALLEST_TEXT))
            for cid, count in shared.items()
        )

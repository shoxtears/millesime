"""Batches for a loss that takes every other document of the batch for a wrong answer."""

import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field


@dataclass
class _Batch:
    rows: list[int] = field(default_factory=list)
    own: set[str] = field(default_factory=set)
    negatives: set[str] = field(default_factory=set)


def article_batches(
    own: Sequence[str],
    negatives: Sequence[Collection[str]],
    size: int,
    chooser: random.Random,
) -> list[list[int]]:
    """Row numbers, such that no document of a batch comes from the article of another row.

    `own` holds the article of each row's positive, `negatives` those of its negatives. Each row
    goes into the first batch that takes it, so a few batches are smaller than `size`.
    """
    order = list(range(len(own)))
    chooser.shuffle(order)
    done: list[list[int]] = []
    unfilled: list[_Batch] = []
    for row in order:
        article, against = own[row], set(negatives[row])
        batch = next(
            (
                b
                for b in unfilled
                if article not in b.own and article not in b.negatives and b.own.isdisjoint(against)
            ),
            None,
        )
        if batch is None:
            batch = _Batch()
            unfilled.append(batch)
        batch.rows.append(row)
        batch.own.add(article)
        batch.negatives |= against
        if len(batch.rows) == size:
            unfilled.remove(batch)
            done.append(batch.rows)
    return done + [b.rows for b in unfilled]

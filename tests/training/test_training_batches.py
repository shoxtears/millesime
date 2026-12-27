import random

from training.batches import article_batches


def rows(count=300, articles=60):
    """Several pairs per article, and negatives that are other pairs' own articles."""
    chooser = random.Random(1)
    own = [f"a{chooser.randrange(articles)}" for _ in range(count)]
    negatives = [
        set(chooser.sample([f"a{i}" for i in range(articles) if f"a{i}" != cid], 2)) for cid in own
    ]
    return own, negatives


def test_no_document_of_a_batch_comes_from_the_article_of_another_pair():
    own, negatives = rows()
    batches = article_batches(own, negatives, 16, random.Random(0))
    for batch in batches:
        for row in batch:
            others = {own[i] for i in batch if i != row}
            others |= {cid for i in batch for cid in negatives[i]}
            assert own[row] not in others


def test_every_pair_is_in_exactly_one_batch_of_at_most_the_size():
    own, negatives = rows()
    batches = article_batches(own, negatives, 16, random.Random(0))
    assert sorted(i for batch in batches for i in batch) == list(range(len(own)))
    assert max(map(len, batches)) == 16


def test_the_batches_depend_on_the_seed_alone():
    own, negatives = rows()
    first = article_batches(own, negatives, 16, random.Random(0))
    assert first == article_batches(own, negatives, 16, random.Random(0))
    assert first != article_batches(own, negatives, 16, random.Random(2))

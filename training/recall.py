"""Article recall of a dense search, the figure the checkpoint is chosen by."""

from collections.abc import Mapping, Sequence


def article_recall(
    ranked: Mapping[str, Sequence[str]], gold: Mapping[str, str], *, k: int = 5
) -> float:
    """`ranked` holds, per question, the article of each chunk from best to worst.

    One value per question, averaged per article and then over articles.
    """
    found: dict[str, list[bool]] = {}
    for question, article in gold.items():
        first = list(dict.fromkeys(ranked[question]))[:k]
        found.setdefault(article, []).append(article in first)
    return sum(sum(values) / len(values) for values in found.values()) / len(found)

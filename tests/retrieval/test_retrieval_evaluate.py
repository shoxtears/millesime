from datetime import date

from millesime.retrieval.evaluate import Query, percentiles, rank, recall_table
from millesime.retrieval.hits import DateRange, Hit


def hit(cid: str, version_id: str) -> Hit:
    return Hit(cid, version_id, "1", "code", b"h", "text", 1.0, DateRange(date(2000, 1, 1), None))


class Scripted:
    name = "scripted"
    requires_date = True

    def __init__(self, hits: dict[str, list[Hit]]) -> None:
        self.hits = hits

    def search(self, query, as_of, k):
        return self.hits[query][:k]


QUERIES = [
    Query("q1", "first", date(2005, 1, 1), "A", "A2", "names the article"),
    Query("q2", "second", date(2005, 1, 1), "B", "B1", "does not"),
]


def test_recall_is_reported_per_stratum_and_overall():
    retriever = Scripted(
        {"first": [hit("A", "A2")], "second": [hit("C", "C1"), hit("B", "B9")]},
    )

    table = recall_table(QUERIES, rank(retriever, QUERIES))

    assert table["all"]["article@1"] == {"found": 1, "of": 2}
    assert table["all"]["article@5"] == {"found": 2, "of": 2}
    assert table["names the article"]["version@5"] == {"found": 1, "of": 1}
    assert table["does not"]["article@1"] == {"found": 0, "of": 1}
    assert table["does not"]["version@5"] == {"found": 0, "of": 1}


def test_percentiles_of_latencies():
    assert percentiles([float(n) for n in range(1, 101)]) == {"p50": 50.5, "p95": 95.05}

from datetime import date

import numpy as np
import psycopg
import pytest

from millesime.index.spec import DIMENSIONS
from millesime.retrieval.approximate import compare
from millesime.store.migrate import migrate

pytestmark = pytest.mark.db


def test_comparison_leaves_no_copy_behind(test_database):
    vectors = np.random.default_rng(0).standard_normal((80, DIMENSIONS)).astype(np.float32)
    with psycopg.connect(test_database) as conn:
        conn.execute("CREATE SCHEMA approximate_test")
        conn.execute("SET LOCAL search_path TO approximate_test, public")
        migrate(conn)
        conn.execute(
            "INSERT INTO article_version SELECT 'A', 'V', 'code', '1', 1, 'VIGUEUR', '', '', '', "
            "'', '2000-01-01', '2999-01-01'"
        )
        conn.execute("INSERT INTO version_interval VALUES ('A', '[2000-01-01,)', 'V')")
        conn.execute("CREATE TABLE vectors PARTITION OF chunk_embedding FOR VALUES IN ('m')")
        for number, vector in enumerate(vectors):
            digest = bytes([number])
            conn.execute("INSERT INTO chunk (hash, prefix, body) VALUES (%s, '', '')", [digest])
            conn.execute("INSERT INTO chunk_version VALUES ('V', %s, %s, '')", [number, digest])
            conn.execute(
                "INSERT INTO chunk_embedding VALUES ('m', %s, %s::halfvec)",
                [digest, str(vector.tolist())],
            )

        result = compare(conn, "m", [(vectors[0], date(2010, 1, 1))])

        left = conn.execute("SELECT to_regclass('approximate_test.retrieval_hnsw_copy')").fetchone()
        conn.rollback()

    assert left == (None,)
    assert isinstance(result, dict)
    runs = result["hnsw"]
    assert isinstance(runs, list)
    assert len(runs) == 6

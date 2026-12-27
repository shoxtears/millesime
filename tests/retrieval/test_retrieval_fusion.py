from millesime.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_is_deterministic():
    lexical = [b"b", b"a", b"c"]
    dense = [b"a", b"b", b"d"]

    fused = reciprocal_rank_fusion([lexical, dense])

    # a and b tie (ranks 1 and 2 each), as do c and d: the hash decides.
    assert [digest for digest, _ in fused] == [b"a", b"b", b"c", b"d"]
    assert fused == reciprocal_rank_fusion([dense, lexical])
    assert fused[0][1] == 1 / 61 + 1 / 62
    assert fused[2][1] == 1 / 63

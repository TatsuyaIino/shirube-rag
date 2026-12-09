from shirube.bm25 import BM25Index
from shirube.fusion import rrf


def test_bm25_ranks_matching_text_first():
    idx = BM25Index(["出張の宿泊費の上限", "在宅勤務の手当", "パスワードの長さ"])
    res = idx.search("宿泊費はいくら", 3)
    assert res[0][0] == 0
    assert all(score > 0 for _, score in res)


def test_bm25_returns_nothing_for_unrelated_query():
    idx = BM25Index(["出張の宿泊費の上限"])
    assert idx.search("xyz", 5) == []


def test_rrf_rewards_agreement_between_rankers():
    fused = dict(rrf({"bm25": [1, 2, 3], "dense": [2, 3, 1]}, k=60))
    assert fused[2] > fused[1]  # 2は両方で上位
    assert abs(fused[2] - (1 / 62 + 1 / 61)) < 1e-12


def test_rrf_weights():
    fused = rrf({"a": [1], "b": [2]}, k=60, weights={"a": 2.0, "b": 1.0})
    assert fused[0][0] == 1

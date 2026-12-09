"""検索結果の統合（ハイブリッド検索）。

BM25 の点数とベクトルの類似度は尺度が違うので、そのまま足せない。
順位だけを使う Reciprocal Rank Fusion（RRF）で混ぜる: score = Σ w / (k + 順位)。
k=60 は元の論文（Cormack ほか 2009）の値で、上位の差を強く効かせすぎないための定数。
"""

from __future__ import annotations


def rrf(rankings: dict[str, list[int]], k: int = 60, weights: dict[str, float] | None = None) -> list[tuple[int, float]]:
    """rankings: {"bm25": [文書の番号を良い順に], "dense": [...]} → [(番号, RRFの点), ...] 良い順。"""
    scores: dict[int, float] = {}
    for name, ranked in rankings.items():
        w = (weights or {}).get(name, 1.0)
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))

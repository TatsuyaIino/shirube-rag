"""検索の評価指標（節の単位で判定する）。

正解は「この質問に答えるのに必要な節」（例: travel:a6）のリスト。検索結果のチャンクが
正解の節を含んでいれば当たりとする。長い節を分けたチャンク（travel:a6#2）も、その節の当たり。
同じ節を2回数えないよう、すでに当たった節は2回目以降は数えない。

- Hit@1     : 1位が正解の節か
- Recall@k  : 正解の節のうち、上位k件に入った割合（正解が2つの質問もある）
- MRR       : 最初に正解が出た順位の逆数の平均（20位までに出なければ0）
- nDCG@k    : 上位ほど重く数える順位の良さ（0〜1）
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Sequence


def _gains(ranked_sections: Sequence[set[str]], gold: set[str], k: int) -> list[int]:
    seen: set[str] = set()
    gains = []
    for secs in ranked_sections[:k]:
        new = (secs & gold) - seen
        gains.append(1 if new else 0)
        seen |= new
    return gains


def hit_at(ranked_sections: Sequence[set[str]], gold: set[str], k: int = 1) -> float:
    return 1.0 if any(secs & gold for secs in ranked_sections[:k]) else 0.0


def recall_at(ranked_sections: Sequence[set[str]], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    found: set[str] = set()
    for secs in ranked_sections[:k]:
        found |= secs & gold
    return len(found) / len(gold)


def reciprocal_rank(ranked_sections: Sequence[set[str]], gold: set[str], k: int = 20) -> float:
    for i, secs in enumerate(ranked_sections[:k], 1):
        if secs & gold:
            return 1.0 / i
    return 0.0


def ndcg_at(ranked_sections: Sequence[set[str]], gold: set[str], k: int) -> float:
    gains = _gains(ranked_sections, gold, k)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


def retrieval_scores(ranked_sections: Sequence[set[str]], gold: Iterable[str]) -> dict[str, float]:
    g = set(gold)
    return {
        "hit@1": hit_at(ranked_sections, g, 1),
        "recall@5": recall_at(ranked_sections, g, 5),
        "recall@20": recall_at(ranked_sections, g, 20),
        "mrr": reciprocal_rank(ranked_sections, g, 20),
        "ndcg@5": ndcg_at(ranked_sections, g, 5),
    }


def mean_scores(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: round(statistics.fmean(r[key] for r in rows), 4) for key in rows[0]}


def abstention_scores(top_scores_answerable: list[float], top_scores_unanswerable: list[float], threshold: float) -> dict[str, float]:
    """1位のリランクの点数がしきい値未満なら「答えられない」とするときの成績。

    - 範囲外を正しく断れた割合（unanswerable_abstained）
    - 答えられる質問を誤って断った割合（answerable_wrongly_abstained）
    """
    ua = sum(1 for s in top_scores_unanswerable if s < threshold)
    aa = sum(1 for s in top_scores_answerable if s < threshold)
    return {
        "threshold": threshold,
        "unanswerable_abstained": round(ua / len(top_scores_unanswerable), 4) if top_scores_unanswerable else 0.0,
        "answerable_wrongly_abstained": round(aa / len(top_scores_answerable), 4) if top_scores_answerable else 0.0,
    }


def auc(positives: list[float], negatives: list[float]) -> float:
    """答えられる質問の点数が、範囲外の質問の点数より高くなる確率（1.0なら完全に分けられる）。"""
    if not positives or not negatives:
        return 0.0
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives)
    return round(wins / (len(positives) * len(negatives)), 4)

"""BM25（キーワード検索）。語は textutil.tokenize（英数字の語＋日本語の文字bi-gram）。"""

from __future__ import annotations

import math
from collections import Counter

from .textutil import tokenize


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        if not texts:
            raise ValueError("検索の対象になる文書がありません")
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths) or 1.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(texts)
        # Lucene と同じ形の idf（負にならない）
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query_tokens: list[str], i: int) -> float:
        doc, length = self.docs[i], self.lengths[i]
        norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
        s = 0.0
        for t in dict.fromkeys(query_tokens):  # 質問の中の同じ語は1回だけ数える
            tf = doc.get(t)
            if tf:
                s += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
        return s

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        q = tokenize(query)
        if not q:
            return []
        scored = [(i, self.score(q, i)) for i in range(len(self.docs))]
        scored = [(i, s) for i, s in scored if s > 0]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:k]

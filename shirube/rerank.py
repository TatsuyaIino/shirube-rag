"""リランク（検索の候補を、質問との関係の強さで並べ直す）。

1段目の検索（BM25・ベクトル）は速さのために「質問」と「文書」を別々にベクトル化する。
リランクでは質問と候補を組にして1つずつ判定するので、精度は上がるが時間がかかる。
そこで、1段目で20件ほどに絞ってから、上位だけをリランクする（2段階の検索）。
"""

from __future__ import annotations

from typing import Protocol

from .llm.base import LLM, LLMError, extract_json


class Reranker(Protocol):
    name: str

    def scores(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """日本語のクロスエンコーダ（既定: hotchpotch/japanese-reranker-cross-encoder-xsmall-v1, MIT）。

    点数は0〜1（関係がある確からしさ）。答えられない質問の判定（しきい値）にも使う。
    """

    def __init__(self, model_name: str = "hotchpotch/japanese-reranker-cross-encoder-xsmall-v1", max_length: int = 512) -> None:
        from sentence_transformers import CrossEncoder  # 重いので使うときだけ読む

        self.model = CrossEncoder(model_name, max_length=max_length, device="cpu")
        self.name = model_name.split("/")[-1]

    def scores(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        out = self.model.predict([(query, p) for p in passages], batch_size=16, show_progress_bar=False)
        return [float(x) for x in out]


RERANK_SYSTEM = "あなたは社内規程の検索結果を、質問に答えるのに役立つ順に並べる係です。"
RERANK_USER = """質問: {query}

候補:
{candidates}

質問に答えるのに必要な情報を含む候補のidを、役立つ順に最大{top_n}件、JSONで返してください。
関係のない候補は入れないでください。形式: {{"ids": ["C3", "C1"]}}"""


class LLMReranker:
    """LLMに候補の一覧を渡して並べ直させる（listwise）。モデルを置けない環境向け。"""

    def __init__(self, llm: LLM, top_n: int = 5) -> None:
        self.llm, self.top_n = llm, top_n
        self.name = f"llm-rerank:{llm.name}"

    def scores(self, query: str, passages: list[str]) -> list[float]:
        listing = "\n".join(f"[C{i + 1}] {p[:500]}" for i, p in enumerate(passages))
        raw = self.llm.complete(RERANK_SYSTEM, RERANK_USER.format(query=query, candidates=listing, top_n=self.top_n), max_tokens=200)
        data = extract_json(raw)
        if not isinstance(data, dict) or not isinstance(data.get("ids"), list):
            raise LLMError("リランクの返答の形が違います")
        ids = data["ids"]
        # 失敗（LLMError）は呼び出し側（pipeline）で受け、リランクなしの順位で続ける
        out = [0.0] * len(passages)
        for rank, cid in enumerate(ids):
            if isinstance(cid, str) and cid.startswith("C") and cid[1:].isdigit():
                i = int(cid[1:]) - 1
                if 0 <= i < len(out) and out[i] == 0.0:
                    out[i] = 1.0 - rank / (len(ids) + 1)
        return out

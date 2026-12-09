"""検索と回答の流れ（RAGパイプライン）。

質問
  → ① BM25（キーワード）とベクトル検索で候補を20件ずつ
  → ② RRFで1つの順位にまとめる（ハイブリッド）
  → ③ 上位をリランク（クロスエンコーダかLLM）
  → ④ 上位5件の抜粋だけをLLMに渡し、引用つきで回答
  → ⑤ 根拠の検証（数字・引用・重なり）。答えがなければ担当部署を案内

どの段階で何が起きたか（順位・点数・時間）を trace に残し、画面と評価で使う。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

from .bm25 import BM25Index
from .chunking import Chunk
from .embeddings import Embedder, VectorIndex
from .fusion import rrf
from .generation import Answer, ExtractiveAnswerer, LLMAnswerer
from .grounding import GroundingReport, verify
from .llm.base import LLMError
from .rerank import Reranker


@dataclass(frozen=True)
class SearchConfig:
    mode: str = "hybrid"        # bm25 | dense | hybrid
    use_context: bool = True    # Contextual Retrieval の文脈を索引に入れるか
    structure: bool = True      # 見出しのパンくずを索引に入れるか
    rerank: bool = True
    k_candidates: int = 20      # 1段目で各検索から取る数
    k_final: int = 5            # LLMに渡す数
    rrf_k: int = 60
    # 1位のリランクの点数がこれ未満なら「答えられない」とする。既定のクロスエンコーダは点数が
    # 0.38〜0.95ほどに集まるため 0.40（評価: reports/retrieval.md）。最後はLLMも抜粋に答えがないか判断する（2段構え）
    min_rerank_score: float = 0.40


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None


@dataclass
class SearchTrace:
    query: str
    config: SearchConfig
    bm25: list[tuple[str, float]] = field(default_factory=list)
    dense: list[tuple[str, float]] = field(default_factory=list)
    fused: list[tuple[str, float]] = field(default_factory=list)
    reranked: list[tuple[str, float]] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None, contexts: dict[str, str] | None = None, reranker: Reranker | None = None) -> None:
        if not chunks:
            raise ValueError("チャンクがありません")
        self.chunks = chunks
        self.embedder = embedder
        self.contexts = contexts or {}
        self.reranker = reranker
        self._bm25: dict[tuple[bool, bool], BM25Index] = {}
        self._vec: dict[tuple[bool, bool], VectorIndex] = {}

    def index_texts(self, use_context: bool, structure: bool) -> list[str]:
        return [c.index_text(self.contexts.get(c.chunk_id) if use_context else None, structure) for c in self.chunks]

    def _bm25_index(self, cfg: SearchConfig) -> BM25Index:
        key = (cfg.use_context, cfg.structure)
        if key not in self._bm25:
            self._bm25[key] = BM25Index(self.index_texts(*key))
        return self._bm25[key]

    def _vector_index(self, cfg: SearchConfig) -> VectorIndex:
        if self.embedder is None:
            raise ValueError("ベクトル検索には埋め込みモデルが必要です")
        key = (cfg.use_context, cfg.structure)
        if key not in self._vec:
            self._vec[key] = VectorIndex(self.embedder.embed_documents(self.index_texts(*key)))
        return self._vec[key]

    def search(self, query: str, cfg: SearchConfig = SearchConfig()) -> tuple[list[Hit], SearchTrace]:
        tr = SearchTrace(query, cfg)
        rankings: dict[str, list[int]] = {}
        bm_rank: dict[int, int] = {}
        de_rank: dict[int, int] = {}
        if cfg.mode in ("bm25", "hybrid"):
            t = time.perf_counter()
            res = self._bm25_index(cfg).search(query, cfg.k_candidates)
            tr.timings_ms["bm25"] = (time.perf_counter() - t) * 1000
            rankings["bm25"] = [i for i, _ in res]
            bm_rank = {i: r for r, (i, _) in enumerate(res, 1)}
            tr.bm25 = [(self.chunks[i].chunk_id, round(s, 3)) for i, s in res]
        if cfg.mode in ("dense", "hybrid"):
            if self.embedder is None:
                raise ValueError("ベクトル検索には埋め込みモデルが必要です")
            t = time.perf_counter()
            qv = self.embedder.embed_query(query)
            res = self._vector_index(cfg).search(qv, cfg.k_candidates)
            tr.timings_ms["dense"] = (time.perf_counter() - t) * 1000
            rankings["dense"] = [i for i, _ in res]
            de_rank = {i: r for r, (i, _) in enumerate(res, 1)}
            tr.dense = [(self.chunks[i].chunk_id, round(s, 4)) for i, s in res]
        fused = rrf(rankings, k=cfg.rrf_k)[: cfg.k_candidates]
        tr.fused = [(self.chunks[i].chunk_id, round(s, 5)) for i, s in fused]
        hits = [Hit(self.chunks[i], s, bm_rank.get(i), de_rank.get(i)) for i, s in fused]
        if cfg.rerank and self.reranker is not None and hits:
            t = time.perf_counter()
            try:
                scores = self.reranker.scores(query, [h.chunk.index_text(self.contexts.get(h.chunk.chunk_id) if cfg.use_context else None) for h in hits])
            except LLMError as e:
                scores = None
                tr.notes.append(f"リランクに失敗したため、1段目の順位のまま続けました（{e}）")
            tr.timings_ms["rerank"] = (time.perf_counter() - t) * 1000
            if scores is not None:
                for h, s in zip(hits, scores, strict=True):
                    h.rerank_score = s
                hits.sort(key=lambda h: -(h.rerank_score or 0.0))  # 同点は1段目の順（安定ソート）
                tr.reranked = [(h.chunk.chunk_id, round(h.rerank_score or 0.0, 4)) for h in hits]
        return hits, tr


@dataclass
class AskResult:
    question: str
    answer: Answer
    hits: list[Hit]
    trace: SearchTrace
    grounding: GroundingReport
    abstained: bool
    reason: str = ""
    contact: str = ""


class Assistant:
    def __init__(self, retriever: Retriever, llm=None) -> None:
        self.retriever = retriever
        self.answerer = LLMAnswerer(llm) if llm is not None else ExtractiveAnswerer()

    def ask(self, question: str, cfg: SearchConfig = SearchConfig()) -> AskResult:
        hits, trace = self.retriever.search(question, cfg)
        top = hits[: cfg.k_final]
        contact = top[0].chunk.contact if top else ""
        # 答えられない質問を先にはじく（リランクの点数が低い＝関係する規程が見つからない）
        if not top or (top[0].rerank_score is not None and top[0].rerank_score < cfg.min_rerank_score):
            empty = Answer(False, [], "関係する規程が見つかりませんでした", self.answerer.name)
            return AskResult(question, empty, hits, trace, verify(empty, []), True, "関係する規程が見つかりませんでした", contact)
        t = time.perf_counter()
        try:
            answer = self.answerer.answer(question, [h.chunk for h in top])
        except LLMError as e:
            answer = ExtractiveAnswerer().answer(question, [h.chunk for h in top])
            answer = replace(answer, missing=f"LLMの呼び出しに失敗したため、抜粋を表示しています（{e}）")
        trace.timings_ms["generate"] = (time.perf_counter() - t) * 1000
        report = verify(answer, [h.chunk for h in top])
        abstained = not answer.answerable
        return AskResult(question, answer, hits, trace, report, abstained, answer.missing if abstained else "", contact)

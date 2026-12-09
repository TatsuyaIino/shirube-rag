"""部品を組み立てて、1つの「社内規程アシスタント」にする（API と CLI で共通）。

設定は環境変数で変える（.env.example 参照）。
- SHIRUBE_DOCS_DIR      文書のフォルダ（既定: data/docs）
- SHIRUBE_CONTEXTS      Contextual Retrieval の文脈の保存先（既定: data/contexts.json）
- SHIRUBE_PROFILE       full（Ruri本体 + クロスエンコーダ。精度重視）/ light（静的埋め込み。軽い）
                        未指定なら、sentence-transformers が入っていれば full
- SHIRUBE_STATIC_MODEL  light で使う静的埋め込みのフォルダ（既定: models/ruri-v3-30m-static-128）
- SHIRUBE_RERANKER      cross-encoder / llm / none（未指定なら full は cross-encoder、light は LLMがあれば llm）
- SHIRUBE_LLM           anthropic / azure / none（未指定なら APIキーがある方）
"""

from __future__ import annotations

import importlib.util
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import Chunk, chunk_documents
from .contextual import ContextStore, Contextualizer
from .documents import Document, load_directory
from .embeddings import CachedEmbedder, Embedder, StaticEmbedder
from .llm import make_llm
from .pipeline import Assistant, Retriever
from .rerank import LLMReranker, Reranker

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Settings:
    docs_dir: Path = field(default_factory=lambda: Path(os.getenv("SHIRUBE_DOCS_DIR", ROOT / "data" / "docs")))
    contexts_path: Path = field(default_factory=lambda: Path(os.getenv("SHIRUBE_CONTEXTS", ROOT / "data" / "contexts.json")))
    profile: str = field(default_factory=lambda: os.getenv("SHIRUBE_PROFILE", ""))
    static_model: Path = field(default_factory=lambda: Path(os.getenv("SHIRUBE_STATIC_MODEL", ROOT / "models" / "ruri-v3-30m-static-128")))
    reranker: str = field(default_factory=lambda: os.getenv("SHIRUBE_RERANKER", ""))
    llm: str = field(default_factory=lambda: os.getenv("SHIRUBE_LLM", ""))
    cache_dir: Path = field(default_factory=lambda: Path(os.getenv("SHIRUBE_CACHE", ROOT / ".cache" / "embeddings")))

    def resolved_profile(self) -> str:
        if self.profile in ("full", "light"):
            return self.profile
        return "full" if importlib.util.find_spec("sentence_transformers") else "light"


class Service:
    """文書の読み込み・索引・回答をまとめて持つ。文書の追加は排他して作り直す。"""

    def __init__(self, settings: Settings | None = None, *, llm=None, embedder: Embedder | None = None, reranker: Reranker | None = None,
                 use_llm_env: bool = True) -> None:
        self.settings = settings or Settings()
        self.lock = threading.Lock()
        self.llm = llm if llm is not None else (make_llm(self.settings.llm or None) if use_llm_env else None)
        self.embedder = embedder if embedder is not None else self._make_embedder()
        self.reranker = reranker if reranker is not None else self._make_reranker()
        self.store = ContextStore(self.settings.contexts_path)
        self.contextualizer = Contextualizer(self.llm, self.store)
        self.docs: list[Document] = load_directory(self.settings.docs_dir) if self.settings.docs_dir.exists() else []
        self._rebuild()

    def _make_embedder(self) -> Embedder:
        if self.settings.resolved_profile() == "full":
            from .embeddings import SentenceTransformerEmbedder

            inner: Embedder = SentenceTransformerEmbedder()
        else:
            inner = StaticEmbedder(self.settings.static_model)
        return CachedEmbedder(inner, self.settings.cache_dir)

    def _make_reranker(self) -> Reranker | None:
        kind = self.settings.reranker or ("cross-encoder" if self.settings.resolved_profile() == "full" else ("llm" if self.llm else "none"))
        if kind == "cross-encoder":
            from .rerank import CrossEncoderReranker

            return CrossEncoderReranker()
        if kind == "llm":
            if self.llm is None:
                raise ValueError("SHIRUBE_RERANKER=llm には LLM の設定（APIキー）が必要です")
            return LLMReranker(self.llm)
        return None

    def _rebuild(self) -> None:
        self.chunks: list[Chunk] = chunk_documents(self.docs) if self.docs else []
        self.contexts = self.contextualizer.contextualize(self.docs, self.chunks) if self.chunks else {}
        self.retriever = Retriever(self.chunks, self.embedder, self.contexts, self.reranker) if self.chunks else None
        self.assistant = Assistant(self.retriever, self.llm) if self.retriever else None

    def add_document(self, doc: Document) -> list[Chunk]:
        with self.lock:
            self.docs = [d for d in self.docs if d.doc_id != doc.doc_id] + [doc]
            self._rebuild()
            self.store.save(note="APIで追加した文書の文脈を含む")
            return [c for c in self.chunks if c.doc_id == doc.doc_id]

    def describe(self) -> dict:
        return {
            "documents": len(self.docs),
            "chunks": len(self.chunks),
            "profile": self.settings.resolved_profile(),
            "embedder": getattr(self.embedder, "name", None),
            "reranker": getattr(self.reranker, "name", None),
            "llm": getattr(self.llm, "name", None),
            "answerer": self.assistant.answerer.name if self.assistant else None,
        }

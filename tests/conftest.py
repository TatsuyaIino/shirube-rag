from __future__ import annotations

from pathlib import Path

import pytest

from shirube.chunking import chunk_documents
from shirube.contextual import ContextStore, Contextualizer
from shirube.documents import load_directory
from shirube.embeddings import HashingEmbedder

ROOT = Path(__file__).resolve().parents[1]
STATIC_128 = ROOT / "models" / "ruri-v3-30m-static-128"


class KeywordReranker:
    """テスト用のリランク。質問の語を含む候補ほど高い点数（0〜1）。"""

    name = "keyword"

    def __init__(self, keyword_scores: dict[str, float] | None = None) -> None:
        self.keyword_scores = keyword_scores or {}

    def scores(self, query: str, passages: list[str]) -> list[float]:
        out = []
        for p in passages:
            s = 0.1
            for kw, v in self.keyword_scores.items():
                if kw in query and kw in p:
                    s = max(s, v)
            out.append(s)
        return out


@pytest.fixture(scope="session")
def docs():
    return load_directory(ROOT / "data" / "docs")


@pytest.fixture(scope="session")
def chunks(docs):
    return chunk_documents(docs)


@pytest.fixture(scope="session")
def contexts(docs, chunks):
    return Contextualizer(None, ContextStore(ROOT / "data" / "contexts.json")).contextualize(docs, chunks)


@pytest.fixture()
def hashing():
    return HashingEmbedder(256)

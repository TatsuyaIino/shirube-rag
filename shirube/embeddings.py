"""埋め込み（ベクトル化）。用途に合わせて差し替えられるよう、同じ形の部品にしている。

- StaticEmbedder: Ruri v3 を蒸留した静的埋め込み。語のベクトルの平均だけで計算でき、
  依存が軽い（numpy と tokenizers）。ブラウザ版も同じ表を使う。
- SentenceTransformerEmbedder: Ruri v3 本体（Transformer）。精度は上がるが重い。
- HashingEmbedder: 文字n-gramをハッシュで次元に割り当てるだけの、テスト用の軽いもの。

本番で Azure OpenAI / Amazon Bedrock / Vertex AI の埋め込みを使う場合も、
embed_documents / embed_query を持つクラスを1つ足せば、ほかの部品は変えずに済む。
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Protocol

import numpy as np


def _l2(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(n, 1e-12)


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    """テスト用。モデルなしで決まったベクトルを返す（意味は分からない）。"""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        t = unicodedata.normalize("NFKC", text).lower()
        v = np.zeros(self.dim, dtype=np.float32)
        for n in (2, 3):
            for i in range(max(0, len(t) - n + 1)):
                h = int.from_bytes(hashlib.blake2b(t[i : i + n].encode(), digest_size=8).digest(), "little")
                v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _l2(np.stack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return _l2(self._vec(text)[None, :])[0]


class StaticEmbedder:
    """蒸留した静的埋め込み（scripts/build_static_model.py で作る）。"""

    def __init__(self, model_dir: str | Path) -> None:
        from tokenizers import Tokenizer

        d = Path(model_dir)
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        rows, dims = int(self.meta["rows"]), int(self.meta["dims"])
        q = np.fromfile(d / "embeddings.i8", dtype=np.int8).reshape(rows, dims)
        scales = np.fromfile(d / "scales.f32", dtype=np.float32)
        self.table = q.astype(np.float32) * scales  # ブラウザ版と同じ値（量子化後）
        self.row_of = np.fromfile(d / "row_of.i32", dtype=np.int32)
        self.tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.dim = dims
        self.name = f"static-ruri-v3-30m-{dims}d"

    def token_ids(self, text: str) -> list[int]:
        """元のトークナイザ（SentencePiece Unigram）での語id。NFKCで正規化してから分ける。"""
        return self.tokenizer.encode(unicodedata.normalize("NFKC", text), add_special_tokens=False).ids

    def _vec(self, text: str) -> np.ndarray:
        ids = np.asarray(self.token_ids(text), dtype=np.int64)
        rows = self.row_of[ids] if len(ids) else np.asarray([], dtype=np.int32)
        rows = rows[rows >= 0]
        if len(rows) == 0:
            return np.zeros(self.dim, dtype=np.float32)
        return self.table[rows].mean(axis=0)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _l2(np.stack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return _l2(self._vec(text)[None, :])[0]


class SentenceTransformerEmbedder:
    """Ruri v3 本体など。検索用の前置き（検索クエリ: / 検索文書: ）をモデルの指定どおり付ける。"""

    def __init__(
        self,
        model_name: str = "cl-nagoya/ruri-v3-30m",
        query_prefix: str = "検索クエリ: ",
        doc_prefix: str = "検索文書: ",
        device: str = "cpu",
    ) -> None:
        from sentence_transformers import SentenceTransformer  # 重いので使うときだけ読む

        self.model = SentenceTransformer(model_name, device=device)
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self.name = model_name.split("/")[-1]

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode([self.doc_prefix + t for t in texts], batch_size=16, convert_to_numpy=True)
        return _l2(np.asarray(v, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        v = self.model.encode([self.query_prefix + text], convert_to_numpy=True)
        return _l2(np.asarray(v, dtype=np.float32))[0]


class CachedEmbedder:
    """同じ文のベクトルを何度も計算しないよう、ディスクに保存する（評価を速くするため）。"""

    def __init__(self, inner: Embedder, cache_dir: str | Path) -> None:
        self.inner, self.dim, self.name = inner, inner.dim, inner.name
        self.dir = Path(cache_dir) / inner.name
        self.dir.mkdir(parents=True, exist_ok=True)

    def _key(self, kind: str, text: str) -> Path:
        return self.dir / (hashlib.sha1(f"{kind}\0{text}".encode()).hexdigest() + ".npy")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        out: list[np.ndarray | None] = []
        missing = []
        for i, t in enumerate(texts):
            p = self._key("d", t)
            if p.exists():
                out.append(np.load(p))
            else:
                out.append(None)
                missing.append(i)
        if missing:
            vecs = self.inner.embed_documents([texts[i] for i in missing])
            for i, v in zip(missing, vecs, strict=True):
                np.save(self._key("d", texts[i]), v)
                out[i] = v
        return np.stack(out) if out else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        p = self._key("q", text)
        if p.exists():
            return np.load(p)
        v = self.inner.embed_query(text)
        np.save(p, v)
        return v


class VectorIndex:
    """メモリ上のベクトル索引（コサイン類似度）。件数が増えたら pgvector などに差し替える前提。"""

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = _l2(np.asarray(vectors, dtype=np.float32))

    def search(self, query_vec: np.ndarray, k: int = 20) -> list[tuple[int, float]]:
        if len(self.vectors) == 0:
            return []
        sims = self.vectors @ query_vec.astype(np.float32)
        order = np.argsort(-sims, kind="stable")[:k]
        return [(int(i), float(sims[i])) for i in order]

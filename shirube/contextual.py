"""Contextual Retrieval（チャンクに「文書の中での位置づけ」を書き足す）。

チャンクだけを見ると「申請は5営業日前まで」が何の申請か分からない。Anthropic が
2024年に公開した Contextual Retrieval の考え方にならい、文書全体とチャンクを LLM に渡して
「この部分は何の規程の、何について定めた箇所か」を1〜2文で書かせ、索引（BM25・ベクトル）に
本文と一緒に入れる。質問で使われそうな言い換え（テレワーク＝リモートワーク など）も書かせる。

LLMの結果はファイルに保存し、同じチャンクでは呼ばない（費用と時間を抑えるため）。
LLMがないときは、見出しのパンくずだけの文脈（structural_context）を使う。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .chunking import Chunk
from .documents import Document
from .llm.base import LLM, LLMError

PROMPT_VERSION = "ctx-v1"

CONTEXT_SYSTEM = (
    "あなたは社内規程の検索システムのために、文書の一部（チャンク）に短い説明を付ける係です。"
    "説明は検索の索引に使います。"
)

CONTEXT_USER = """<document title="{title}">
{document}
</document>

上の文書の中の、次の部分について説明を書いてください。
<chunk path="{path}">
{chunk}
</chunk>

決まり:
- この部分が、どの文書のどの条（または項目）で、何について定めているかを書く
- 「前条」「この場合」など、ほかの部分を指す言葉があれば、何を指すかを補う
- 社員が質問するときに使いそうな言い換えを、本文にない言葉で2〜4個含める（例: リモートワーク→テレワーク）
- 本文にない数字や条件は書かない
- 日本語で1〜2文、120字以内。説明の文だけを返す"""


def structural_context(chunk: Chunk) -> str:
    """LLMを使わない文脈（見出しのパンくず）。"""
    return f"{chunk.path()}の内容。"


def chunk_key(chunk: Chunk) -> str:
    return hashlib.sha1(f"{PROMPT_VERSION}\0{chunk.chunk_id}\0{chunk.text}".encode()).hexdigest()[:16]


@dataclass
class ContextRecord:
    chunk_id: str
    context: str
    generator: str
    prompt_version: str = PROMPT_VERSION
    created: str = ""


class ContextStore:
    """生成した文脈の保存先（JSON）。キーは chunk_id と本文のハッシュ（本文が変われば作り直す）。"""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.records: dict[str, ContextRecord] = {}
        if self.path and self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for key, r in raw.get("contexts", {}).items():
                self.records[key] = ContextRecord(**r)

    def get(self, chunk: Chunk) -> ContextRecord | None:
        return self.records.get(chunk_key(chunk))

    def put(self, chunk: Chunk, record: ContextRecord) -> None:
        self.records[chunk_key(chunk)] = record

    def save(self, note: str = "") -> None:
        if not self.path:
            return
        payload = {
            "prompt_version": PROMPT_VERSION,
            "note": note,
            "contexts": {k: vars(v) for k, v in sorted(self.records.items(), key=lambda kv: kv[1].chunk_id)},
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


class Contextualizer:
    def __init__(self, llm: LLM | None = None, store: ContextStore | None = None) -> None:
        self.llm = llm
        self.store = store or ContextStore()

    def context_for(self, doc: Document, chunk: Chunk) -> tuple[str, str]:
        """(文脈の文, 出どころ) を返す。出どころは cache / llm / structure。"""
        rec = self.store.get(chunk)
        if rec:
            return rec.context, "cache"
        if self.llm is not None:
            try:
                text = self.llm.complete(
                    CONTEXT_SYSTEM,
                    CONTEXT_USER.format(title=doc.title, document=doc.text, path=chunk.path(), chunk=chunk.text),
                    max_tokens=200,
                ).strip()
                if text:
                    self.store.put(
                        chunk,
                        ContextRecord(chunk.chunk_id, text, self.llm.name, created=datetime.now(UTC).isoformat(timespec="seconds")),
                    )
                    return text, "llm"
            except LLMError:
                pass  # 失敗したら構造の文脈で続ける（検索は止めない）
        return structural_context(chunk), "structure"

    def contextualize(self, docs: list[Document], chunks: list[Chunk]) -> dict[str, str]:
        by_id = {d.doc_id: d for d in docs}
        return {c.chunk_id: self.context_for(by_id[c.doc_id], c)[0] for c in chunks}

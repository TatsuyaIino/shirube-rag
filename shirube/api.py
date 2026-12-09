"""Web API（FastAPI）。

    uvicorn shirube.api:app --port 8000      # または: python -m shirube serve

- GET  /health            状態（文書数・使っているモデル）
- GET  /documents         文書の一覧
- POST /documents         文書の追加（.md / .txt / .pdf、2MBまで）
- POST /search            検索だけ（各段の順位と点数つき）
- POST /ask               回答（引用・根拠の検証・各段の記録つき）

SHIRUBE_API_TOKEN を設定すると、/health 以外は「Authorization: Bearer <トークン>」が必要になる。
社内で公開するときは、この上に会社のSSO（Entra ID など）を置く想定。
"""

from __future__ import annotations

import os
import secrets
import tempfile
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from . import __version__
from .documents import doc_id_from_path, load_file
from .pipeline import AskResult, Hit, SearchConfig, SearchTrace
from .service import Service

MAX_UPLOAD = 2 * 1024 * 1024
ALLOWED = {".md", ".txt", ".pdf"}
_bearer = HTTPBearer(auto_error=False)


class SearchOptions(BaseModel):
    mode: str = Field("hybrid", pattern="^(bm25|dense|hybrid)$")
    use_context: bool = True
    rerank: bool = True
    k_final: int = Field(5, ge=1, le=10)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    options: SearchOptions = SearchOptions()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    options: SearchOptions = SearchOptions()


def _cfg(o: SearchOptions) -> SearchConfig:
    return SearchConfig(mode=o.mode, use_context=o.use_context, rerank=o.rerank, k_final=o.k_final)


def _hit(h: Hit) -> dict:
    return {
        "chunk_id": h.chunk.chunk_id,
        "section_id": h.chunk.section_id,
        "path": h.chunk.path(),
        "text": h.chunk.text,
        "score": round(h.score, 5),
        "bm25_rank": h.bm25_rank,
        "dense_rank": h.dense_rank,
        "rerank_score": None if h.rerank_score is None else round(h.rerank_score, 4),
    }


def _trace(t: SearchTrace) -> dict:
    d = asdict(t)
    d["timings_ms"] = {k: round(v, 1) for k, v in t.timings_ms.items()}
    return d


def _ask(r: AskResult, k_final: int) -> dict:
    by_id = {h.chunk.chunk_id: h.chunk for h in r.hits}
    return {
        "question": r.question,
        "answerable": r.answer.answerable and not r.abstained,
        "answer": [{"text": s.text, "citations": s.chunk_ids} for s in r.answer.sentences],
        "citations": [{"chunk_id": cid, "path": by_id[cid].path(), "text": by_id[cid].text} for cid in r.answer.cited_chunk_ids() if cid in by_id],
        "missing": r.answer.missing,
        "abstained": r.abstained,
        "reason": r.reason,
        "contact": r.contact,
        "grounding": {"ok": r.grounding.ok, "issues": r.grounding.issues, "mean_support": round(r.grounding.mean_support, 3)},
        "generator": r.answer.generator,
        "hits": [_hit(h) for h in r.hits[:k_final]],
        "trace": _trace(r.trace),
    }


def create_app(service: Service | None = None, token: str | None = None) -> FastAPI:
    app = FastAPI(title="Shirube（しるべ）社内規程アシスタント", version=__version__)
    expected = token if token is not None else os.getenv("SHIRUBE_API_TOKEN", "")
    state: dict[str, Service] = {}

    def svc() -> Service:
        if "s" not in state:
            state["s"] = service or Service()
        return state["s"]

    def auth(cred: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> None:  # noqa: B008  FastAPIの書き方
        if not expected:
            return
        if cred is None or not secrets.compare_digest(cred.credentials, expected):
            raise HTTPException(401, "認証が必要です（Authorization: Bearer <トークン>）")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, **svc().describe()}

    @app.get("/documents", dependencies=[Depends(auth)])
    def documents() -> list[dict]:
        s = svc()
        counts: dict[str, int] = {}
        for c in s.chunks:
            counts[c.doc_id] = counts.get(c.doc_id, 0) + 1
        return [{"doc_id": d.doc_id, "title": d.title, "chunks": counts.get(d.doc_id, 0), "contact": d.contact,
                 "updated": d.meta.get("updated", "")} for d in s.docs]

    @app.post("/documents", dependencies=[Depends(auth)])
    async def upload(file: UploadFile = File(...)) -> dict:  # noqa: B008  FastAPIの書き方
        name = Path(file.filename or "").name
        suffix = Path(name).suffix.lower()
        if suffix not in ALLOWED:
            raise HTTPException(400, f"対応していない形式です（{', '.join(sorted(ALLOWED))}）")
        data = await file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "ファイルが大きすぎます（2MBまで）")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(data)
            try:
                doc = load_file(path)
            except Exception as e:  # 壊れたPDFなど
                raise HTTPException(400, f"文書を読めませんでした: {e}") from e
        if not doc.text.strip():
            raise HTTPException(400, "文書に文字がありません（画像だけのPDFは文字起こしが必要です）")
        chunks = svc().add_document(doc)
        return {"doc_id": doc.doc_id or doc_id_from_path(Path(name)), "title": doc.title, "chunks": [c.chunk_id for c in chunks]}

    @app.post("/search", dependencies=[Depends(auth)])
    def search(req: SearchRequest) -> dict:
        s = svc()
        if s.retriever is None:
            raise HTTPException(409, "文書がありません")
        cfg = _cfg(req.options)
        hits, trace = s.retriever.search(req.query, cfg)
        return {"hits": [_hit(h) for h in hits[: max(cfg.k_final, 10)]], "trace": _trace(trace)}

    @app.post("/ask", dependencies=[Depends(auth)])
    def ask(req: AskRequest) -> dict:
        s = svc()
        if s.assistant is None:
            raise HTTPException(409, "文書がありません")
        cfg = _cfg(req.options)
        return _ask(s.assistant.ask(req.question, cfg), cfg.k_final)

    return app


app = create_app()

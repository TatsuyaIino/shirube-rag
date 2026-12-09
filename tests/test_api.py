import io

import pytest
from fastapi.testclient import TestClient

from shirube.api import create_app
from shirube.llm import ScriptedLLM
from shirube.service import Service, Settings

from .conftest import ROOT, KeywordReranker


@pytest.fixture()
def client(tmp_path, hashing):
    import shutil

    docs = tmp_path / "docs"
    shutil.copytree(ROOT / "data" / "docs", docs)
    shutil.copy(ROOT / "data" / "contexts.json", tmp_path / "contexts.json")
    llm = ScriptedLLM(lambda s, u: '{"answerable": true, "answer": [{"text": "上限は12,000円です。", "sources": ["S1"]}]}'
                      if "宿泊" in u else '{"answerable": false, "answer": [], "missing": "規程に記載がありません"}')
    settings = Settings(docs_dir=docs, contexts_path=tmp_path / "contexts.json", profile="light", cache_dir=tmp_path / "cache")
    svc = Service(settings, llm=llm, embedder=hashing, reranker=KeywordReranker({"宿泊": 0.9, "ホテル": 0.9, "食堂": 0.5}))
    return TestClient(create_app(svc, token="secret-token"))


H = {"Authorization": "Bearer secret-token"}


def test_health_is_open_and_reports_components(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["documents"] == 10 and r.json()["chunks"] == 77


def test_token_is_required(client):
    assert client.post("/search", json={"query": "宿泊費"}).status_code == 401
    assert client.post("/search", json={"query": "宿泊費"}, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_search_returns_stages(client):
    r = client.post("/search", json={"query": "宿泊費の上限"}, headers=H).json()
    assert r["hits"][0]["rerank_score"] == 0.9
    assert set(r["trace"]["timings_ms"]) >= {"bm25", "dense", "rerank"}


def test_ask_returns_citations_and_grounding(client):
    r = client.post("/ask", json={"question": "一般社員の宿泊費の上限は？"}, headers=H).json()
    assert r["answerable"] and r["citations"] and r["grounding"]["ok"]


def test_ask_abstains_out_of_scope(client):
    r = client.post("/ask", json={"question": "社員食堂は何時から？"}, headers=H).json()
    assert not r["answerable"] and r["missing"]


def test_upload_markdown_document(client):
    md = "---\ntitle: 社員食堂の案内\nowner: 総務部\ncontact: 内線1234\n---\n# 社員食堂の案内\n## 第1条（営業時間）\n社員食堂は11時30分から14時まで営業する。\n"
    r = client.post("/documents", files={"file": ("11_cafeteria.md", io.BytesIO(md.encode()), "text/markdown")}, headers=H)
    assert r.status_code == 200 and r.json()["chunks"]
    hits = client.post("/search", json={"query": "社員食堂の営業時間", "options": {"rerank": False}}, headers=H).json()["hits"]
    assert hits[0]["section_id"].startswith("cafeteria:")


def test_upload_rejects_other_types(client):
    r = client.post("/documents", files={"file": ("x.exe", io.BytesIO(b"MZ"), "application/octet-stream")}, headers=H)
    assert r.status_code == 400

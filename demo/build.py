"""ブラウザ版デモのファイルを作る（demo/site/）。

    python demo/build.py

- model/   : 静的埋め込み（128次元・int8）と、元のトークナイザの語彙（SentencePiece Unigram）
- data/    : チャンク（文脈つき）・文書・評価の質問・評価結果
- src/     : 画面で読めるようにしたソースコード
- index.html : 画面（demo/src の index.html に style.css・engine.js・app.js を埋め込む）
- demo/parity_expected.json : Python版の結果（demo/parity_test.mjs で、ブラウザ版と同じになるか比べる）
"""

from __future__ import annotations

import base64
import json
import shutil
import sys
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shirube.chunking import chunk_documents  # noqa: E402
from shirube.contextual import ContextStore, Contextualizer  # noqa: E402
from shirube.documents import load_directory  # noqa: E402
from shirube.embeddings import StaticEmbedder  # noqa: E402
from shirube.generation import Answer, AnswerSentence  # noqa: E402
from shirube.grounding import verify  # noqa: E402
from shirube.pipeline import Retriever, SearchConfig  # noqa: E402
from shirube.textutil import char_bigrams, numbers_with_units, split_sentences, tokenize  # noqa: E402

SITE = ROOT / "demo" / "site"
SRC = ROOT / "demo" / "src"
MODEL = ROOT / "models" / "ruri-v3-30m-static-128"
CODE_FILES = [
    "README.md", "README.en.md",
    "shirube/pipeline.py", "shirube/chunking.py", "shirube/contextual.py", "shirube/bm25.py", "shirube/fusion.py",
    "shirube/embeddings.py", "shirube/rerank.py", "shirube/generation.py", "shirube/grounding.py", "shirube/textutil.py",
    "shirube/documents.py", "shirube/service.py", "shirube/api.py", "shirube/__main__.py",
    "shirube/llm/base.py", "shirube/llm/anthropic.py", "shirube/llm/azure_openai.py",
    "evals/metrics.py", "evals/run_eval.py", "scripts/build_static_model.py",
    "demo/src/engine.js", "demo/src/app.js", "demo/parity_test.mjs",
    "tests/test_pipeline.py", "tests/test_generation_grounding.py", "tests/test_api.py", "tests/test_chunking.py",
    "Dockerfile", ".github/workflows/ci.yml", "pyproject.toml",
]


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def build_model() -> None:
    out = SITE / "model"
    out.mkdir(parents=True, exist_ok=True)
    tok = json.loads((MODEL / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    assert not any("\n" in p for p, _ in vocab), "改行を含む語があると pieces.txt が壊れる"
    (out / "pieces.txt").write_text("\n".join(p for p, _ in vocab), encoding="utf-8")
    write_json(out / "added.json", [[a["content"], a["id"]] for a in tok.get("added_tokens", [])])
    # 公開先はバイナリの形式を配れないため、Base64 の文字にして置く（ブラウザで元のバイト列に戻す）
    blobs = {
        "scores.f64": np.asarray([s for _, s in vocab], dtype="<f8").tobytes(),
        "embeddings.i8": (MODEL / "embeddings.i8").read_bytes(),
        "scales.f32": (MODEL / "scales.f32").read_bytes(),
        "row_of.i32": (MODEL / "row_of.i32").read_bytes(),
    }
    for name, data in blobs.items():
        (out / f"{name}.b64.txt").write_text(base64.b64encode(data).decode("ascii"), encoding="ascii")
    meta = json.loads((MODEL / "meta.json").read_text(encoding="utf-8"))
    meta["unk_id"] = tok["model"].get("unk_id", 0)
    write_json(out / "meta.json", meta)
    sizes = {p.name: p.stat().st_size for p in sorted(out.iterdir()) if p.name != "manifest.json"}
    write_json(out / "manifest.json", sizes)


def build_data(docs, chunks, contexts) -> None:
    write_json(SITE / "data" / "chunks.json", [
        {"chunk_id": c.chunk_id, "section_id": c.section_id, "doc_id": c.doc_id, "doc_title": c.doc_title,
         "breadcrumb": c.breadcrumb, "path": c.path(), "text": c.text, "contact": c.contact, "part": c.part}
        for c in chunks
    ])
    write_json(SITE / "data" / "contexts.json", contexts)
    files = {p.stem: p.name for p in (ROOT / "data" / "docs").glob("*.md")}
    write_json(SITE / "data" / "docs.json", [
        {"doc_id": d.doc_id, "title": d.title, "meta": d.meta, "text": d.text, "file": Path(d.source).name if d.source else files.get(d.doc_id, "")}
        for d in docs
    ])
    qs = [json.loads(line) for line in (ROOT / "data" / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    write_json(SITE / "data" / "questions.json", qs)
    rep = json.loads((ROOT / "reports" / "retrieval.json").read_text(encoding="utf-8"))
    slim = {
        "meta": {k: v for k, v in rep["meta"].items() if k != "questions"},
        "runs": [{k: v for k, v in r.items() if k != "per_question"} for r in rep["runs"]],
        "misses": {r["key"]: [pq for pq in r["per_question"] if pq["answerable"] and pq["hit@1"] < 1] for r in rep["runs"]},
        "tags": rep["tags"],
        "answers": [{k: v for k, v in a.items() if k != "rows"} for a in rep["answers"]],
    }
    write_json(SITE / "data" / "eval.json", slim)


def build_code() -> None:
    listed = []
    for rel in CODE_FILES:
        p = ROOT / rel
        if not p.exists():
            print(f"（ない）{rel}", file=sys.stderr)
            continue
        stored = "src/" + rel.replace(".github/", "github/") + ".txt"  # 「.」で始まるフォルダは公開先で扱えないことがある
        dst = SITE / stored
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
        listed.append({"path": rel, "file": stored, "lines": len(p.read_text(encoding="utf-8").splitlines())})
    write_json(SITE / "src" / "files.json", listed)


def build_page(public: bool = False) -> None:
    page = (SRC / "index.html").read_text(encoding="utf-8")
    if public:
        # 公開デモ（GitHub Pages）：LLM を呼ばない抜粋モード。画面にもそう明記される
        page = page.replace("<title>Shirube 社内規程RAG</title>", "<title>Shirube 社内規程RAG（公開デモ）</title>")
        page = page.replace('<script type="module">', '<script>window.SHIRUBE_PUBLIC = true;</script>\n<script type="module">', 1)
    css = (SRC / "style.css").read_text(encoding="utf-8")
    js = (SRC / "engine.js").read_text(encoding="utf-8") + "\n" + (SRC / "app.js").read_text(encoding="utf-8")
    assert "</script" not in js and "</style" not in css
    page = page.replace("/*__STYLE__*/", css).replace("/*__SCRIPT__*/", js)
    (SITE / "index.html").write_text(page, encoding="utf-8")


def build_parity(docs, chunks, contexts, questions) -> None:
    emb = StaticEmbedder(MODEL)
    samples = [q["question"] for q in questions] + [c.text for c in chunks[:30]] + [
        "VPNのE-809エラー", "Wi-Fiが遅い 1.5年", "東京-大阪の出張", "全角ＡＢＣ１２３と半角abc", "12,000円と1万5千円",
        "絵文字😀と記号①", "  空白  が  多い  ", "<s>特別な語</s>", "改行\nあり\n", "",
    ]
    tok_cases = [{"text": t, "tokens": tokenize(t), "numbers": sorted(numbers_with_units(t)), "sentences": split_sentences(t),
                  "bigrams": len(char_bigrams(t)), "ids": emb.token_ids(t)} for t in samples]
    vec_cases = [{"text": t, "vec": [round(float(x), 7) for x in emb.embed_query(t)]} for t in samples[:5] + [chunks[0].text]]
    raw_docs = [{"file": Path(d.source).name, "doc_id": d.doc_id, "raw": Path(d.source).read_text(encoding="utf-8")} for d in docs]
    chunk_cases = [{"chunk_id": c.chunk_id, "path": c.path(), "text": c.text} for c in chunks]
    r = Retriever(chunks, emb, contexts)
    search_cases = []
    for q in questions:
        for mode in ("bm25", "dense", "hybrid"):
            hits, _ = r.search(q["question"], SearchConfig(mode=mode, rerank=False))
            search_cases.append({"q": q["question"], "mode": mode, "ids": [h.chunk.chunk_id for h in hits]})
    by = {c.chunk_id: c for c in chunks}
    ans = [
        [("一般社員の大阪市での宿泊費の上限は12,000円です。", ["travel:a6"])],
        [("宿泊費の上限は15,000円です。", ["travel:a6"]), ("申請は5営業日前までです。", ["travel:a3"]), ("根拠のない文。", [])],
        [("テレワークは週3日までです。", ["remote-work:a3", "?S9"])],
    ]
    ground_cases = []
    for a in ans:
        answer = Answer(True, [AnswerSentence(t, ids) for t, ids in a])
        retrieved = [by[i] for _, ids in a for i in ids if i in by]
        rep = verify(answer, retrieved)
        ground_cases.append({"sentences": [{"text": t, "chunk_ids": ids} for t, ids in a], "retrieved": [c.chunk_id for c in retrieved],
                             "issues": [s.issues for s in rep.sentences], "support": [s.support for s in rep.sentences]})
    write_json(ROOT / "demo" / "parity_expected.json", {
        "tokenize": tok_cases, "vectors": vec_cases, "docs": raw_docs, "chunks": chunk_cases, "search": search_cases, "grounding": ground_cases,
        "nfkc_note": unicodedata.unidata_version,
    })


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="ブラウザ版デモのファイルを作る")
    ap.add_argument("--public", action="store_true", help="公開デモ（LLM を呼ばない抜粋モード）として作る")
    args = ap.parse_args(argv)
    docs = load_directory(ROOT / "data" / "docs")
    chunks = chunk_documents(docs)
    contexts = Contextualizer(None, ContextStore(ROOT / "data" / "contexts.json")).contextualize(docs, chunks)
    questions = [json.loads(line) for line in (ROOT / "data" / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if SITE.exists():
        shutil.rmtree(SITE)
    build_model()
    build_data(docs, chunks, contexts)
    build_code()
    build_parity(docs, chunks, contexts, questions)
    if (SRC / "app.js").exists():
        build_page(public=args.public)
    total = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file())
    print(f"demo/site: {sum(1 for p in SITE.rglob('*') if p.is_file())} ファイル, {total / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

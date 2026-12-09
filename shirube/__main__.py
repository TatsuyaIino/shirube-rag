"""コマンドラインの入口。

    python -m shirube ask "大阪出張のホテル代はいくらまで？"
    python -m shirube search "テレワーク 週何日" --mode bm25
    python -m shirube contextualize [--refresh]   # 文脈をLLMで作る（APIキーが必要）
    python -m shirube serve [--port 8000]
    python -m shirube eval [--quick]
"""

from __future__ import annotations

import argparse
import sys

from .pipeline import SearchConfig


def _cfg(args) -> SearchConfig:
    return SearchConfig(mode=args.mode, use_context=not args.no_context, rerank=not args.no_rerank)


def _print_trace(trace) -> None:
    times = "、".join(f"{k} {v:.0f}ms" for k, v in trace.timings_ms.items())
    print(f"\n［検索の記録］{times}")
    for name, rows in (("BM25", trace.bm25), ("ベクトル", trace.dense), ("RRFで統合", trace.fused), ("リランク", trace.reranked)):
        if rows:
            print(f"  {name}: " + " / ".join(f"{cid}({s})" for cid, s in rows[:5]))
    for n in trace.notes:
        print(f"  ※ {n}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="shirube", description="Shirube（しるべ）社内規程アシスタント")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ask", "search"):
        p = sub.add_parser(name)
        p.add_argument("text")
        p.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
        p.add_argument("--no-context", action="store_true")
        p.add_argument("--no-rerank", action="store_true")
    p = sub.add_parser("contextualize")
    p.add_argument("--refresh", action="store_true", help="保存済みの文脈も作り直す")
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("eval")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("shirube.api:app", host=args.host, port=args.port)
        return 0
    if args.cmd == "eval":
        from evals.run_eval import main as run_eval

        return run_eval(args.rest)

    from .service import Service

    if args.cmd == "contextualize":
        from .contextual import ContextStore, Contextualizer
        from .llm import make_llm

        llm = make_llm(None)
        if llm is None:
            print("LLMのAPIキー（ANTHROPIC_API_KEY など）が設定されていません", file=sys.stderr)
            return 2
        svc = Service(llm=llm, reranker=None)
        store = ContextStore(svc.settings.contexts_path)
        if args.refresh:
            store.records.clear()
        ctx = Contextualizer(llm, store)
        made = 0
        for doc in svc.docs:
            for c in [c for c in svc.chunks if c.doc_id == doc.doc_id]:
                _, origin = ctx.context_for(doc, c)
                made += origin == "llm"
        store.save(note=f"{llm.name} で作成")
        print(f"{made} 件の文脈を作りました（保存先: {svc.settings.contexts_path}）")
        return 0

    svc = Service()
    cfg = _cfg(args)
    if args.cmd == "search":
        hits, trace = svc.retriever.search(args.text, cfg)  # type: ignore[union-attr]
        for i, h in enumerate(hits[:10], 1):
            rr = "" if h.rerank_score is None else f" リランク {h.rerank_score:.3f}"
            print(f"{i:2d}. {h.chunk.chunk_id:22s} {h.chunk.path()}{rr}")
        _print_trace(trace)
        return 0

    r = svc.assistant.ask(args.text, cfg)  # type: ignore[union-attr]
    if r.abstained:
        print(f"答えが見つかりませんでした。{r.reason or r.answer.missing}")
        if r.contact:
            print(f"問い合わせ先の候補: {r.contact}")
    else:
        for s in r.answer.sentences:
            print(f"{s.text} [{', '.join(s.chunk_ids)}]")
        print("\n根拠:")
        by_id = {h.chunk.chunk_id: h.chunk for h in r.hits}
        for cid in r.answer.cited_chunk_ids():
            if cid in by_id:
                print(f"  {cid}: {by_id[cid].path()}")
        print("\n根拠の検証: " + ("問題なし" if r.grounding.ok else "要確認 — " + " / ".join(r.grounding.issues)))
    print(f"（回答の作り方: {r.answer.generator}）")
    _print_trace(r.trace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

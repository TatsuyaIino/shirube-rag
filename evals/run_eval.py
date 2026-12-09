"""検索の評価を、設定を変えながらまとめて実行し、reports/ に結果を書く。

    python -m evals.run_eval            # すべて（Ruri本体とリランクのモデルを使う。初回はダウンロードあり）
    python -m evals.run_eval --quick    # 重いモデルを使わない設定だけ
    python -m evals.run_eval --llm anthropic   # LLMの回答も評価する（APIキーが必要。費用がかかる）

評価データ（data/eval/questions.jsonl）は、架空の社内規程10文書に対する質問64問
（答えられる54問・範囲外10問）。開発者が作った小さなセットなので、数字は「部品ごとの
効果の比べ方」を示すもので、実際の社内文書での精度を約束するものではない。
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from shirube import __version__
from shirube.chunking import Chunk, chunk_documents
from shirube.contextual import ContextStore, Contextualizer
from shirube.documents import load_directory
from shirube.embeddings import CachedEmbedder, StaticEmbedder
from shirube.pipeline import Assistant, Retriever, SearchConfig
from shirube.textutil import normalize

from .metrics import abstention_scores, auc, mean_scores, retrieval_scores

ROOT = Path(__file__).resolve().parents[1]
STATIC = {d: ROOT / "models" / f"ruri-v3-30m-static-{d}" for d in (64, 128, 256)}


@dataclass(frozen=True)
class Run:
    key: str
    label: str
    chunks: str               # structure | fixed（300字）| fixed100
    embedder: str | None      # static64 | static128 | static256 | ruri | None
    reranker: str | None      # xsmall | None
    cfg: SearchConfig
    heavy: bool = False       # Ruri本体やリランクのモデルを使うか（--quick では飛ばす）


BM = SearchConfig(mode="bm25", rerank=False)
DE = SearchConfig(mode="dense", rerank=False)
HY = SearchConfig(mode="hybrid", rerank=False)
RUNS = [
    Run("fixed-bm25", "固定長300字 + BM25（よくある素朴な作り）", "fixed", None, None, replace(BM, use_context=False, structure=False)),
    Run("fixed-dense128", "固定長300字 + ベクトル（静的128次元）", "fixed", "static128", None, replace(DE, use_context=False, structure=False)),
    Run("fixed100-bm25", "固定長100字 + BM25", "fixed100", None, None, replace(BM, use_context=False, structure=False)),
    Run("fixed100-hybrid128", "固定長100字 + ハイブリッド（BM25 + 静的128）", "fixed100", "static128", None, replace(HY, use_context=False, structure=False)),
    Run("struct-bm25-body", "構造チャンク + BM25（本文だけ）", "structure", None, None, replace(BM, use_context=False, structure=False)),
    Run("struct-bm25-path", "構造チャンク + BM25（見出しも索引に）", "structure", None, None, replace(BM, use_context=False)),
    Run("struct-bm25-ctx", "構造チャンク + BM25 + 文脈（Contextual Retrieval）", "structure", None, None, BM),
    Run("struct-dense64-ctx", "構造 + ベクトル（静的64次元）+ 文脈", "structure", "static64", None, DE),
    Run("struct-dense128-ctx", "構造 + ベクトル（静的128次元）+ 文脈", "structure", "static128", None, DE),
    Run("struct-dense256-ctx", "構造 + ベクトル（静的256次元）+ 文脈", "structure", "static256", None, DE),
    Run("struct-ruri-ctx", "構造 + ベクトル（Ruri v3-30m 本体）+ 文脈", "structure", "ruri", None, DE, heavy=True),
    Run("hybrid128-noctx", "ハイブリッド（BM25 + 静的128）文脈なし", "structure", "static128", None, replace(HY, use_context=False)),
    Run("hybrid128-ctx", "ハイブリッド（BM25 + 静的128）+ 文脈 ※ブラウザ版の1段目", "structure", "static128", None, HY),
    Run("hybrid-ruri-ctx", "ハイブリッド（BM25 + Ruri本体）+ 文脈", "structure", "ruri", None, HY, heavy=True),
    Run("hybrid128-ctx-rerank", "ハイブリッド（静的128）+ 文脈 + リランク", "structure", "static128", "xsmall", replace(HY, rerank=True), heavy=True),
    Run("hybrid-ruri-ctx-rerank", "ハイブリッド（Ruri本体）+ 文脈 + リランク ※API版の既定", "structure", "ruri", "xsmall", replace(HY, rerank=True), heavy=True),
]
TAG_RUNS = ["fixed-bm25", "struct-bm25-ctx", "hybrid128-ctx", "hybrid128-ctx-rerank", "hybrid-ruri-ctx-rerank"]
THRESHOLDS = [0.3, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.5, 0.6]


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class Components:
    """モデルは重いので、使うときに1回だけ読む。"""

    def __init__(self, cache: Path) -> None:
        self.cache = cache
        self._emb: dict[str, object] = {}
        self._rr: dict[str, object] = {}

    def embedder(self, name: str | None):
        if name is None:
            return None
        if name not in self._emb:
            if name.startswith("static"):
                inner = StaticEmbedder(STATIC[int(name[len("static"):])])
            elif name == "ruri":
                from shirube.embeddings import SentenceTransformerEmbedder

                inner = SentenceTransformerEmbedder("cl-nagoya/ruri-v3-30m")
            else:
                raise ValueError(name)
            self._emb[name] = CachedEmbedder(inner, self.cache)  # type: ignore[arg-type]
        return self._emb[name]

    def reranker(self, name: str | None):
        if name is None:
            return None
        if name not in self._rr:
            from shirube.rerank import CrossEncoderReranker

            self._rr[name] = CrossEncoderReranker()
        return self._rr[name]


def contains_fact(answer_text: str, fact: str) -> bool:
    return normalize(fact).replace(" ", "") in normalize(answer_text).replace(" ", "")


def evaluate_run(run: Run, chunks: list[Chunk], contexts: dict[str, str], comps: Components, questions: list[dict]) -> dict:
    retriever = Retriever(chunks, comps.embedder(run.embedder), contexts if run.chunks == "structure" else {}, comps.reranker(run.reranker))
    retriever.search("ウォームアップ", run.cfg)  # 索引を作る時間を、1問あたりの時間から外す
    per_q, rows, times, ctx_chars = [], [], [], []
    top_ans, top_unans = [], []
    for q in questions:
        hits, trace = retriever.search(q["question"], run.cfg)
        times.append(sum(trace.timings_ms.values()))
        ctx_chars.append(sum(len(h.chunk.text) for h in hits[: run.cfg.k_final]))
        top = hits[0].rerank_score if hits and hits[0].rerank_score is not None else None
        if not q["answerable"]:
            if top is not None:
                top_unans.append(top)
            per_q.append({"id": q["id"], "answerable": False, "top1": hits[0].chunk.chunk_id if hits else "", "top_rerank": top})
            continue
        if top is not None:
            top_ans.append(top)
        ranked = [h.chunk.sections() for h in hits]
        s = retrieval_scores(ranked, q["gold"])
        rows.append(s)
        first = next((i for i, secs in enumerate(ranked, 1) if secs & set(q["gold"])), None)
        per_q.append({"id": q["id"], "answerable": True, "tags": q.get("tags", []), "top1": hits[0].chunk.chunk_id if hits else "",
                      "first_gold_rank": first, "top_rerank": top, **s})
    out = {
        "key": run.key,
        "label": run.label,
        "chunks": run.chunks,
        "n_chunks": len(chunks),
        "embedder": getattr(retriever.embedder, "name", None),
        "reranker": getattr(retriever.reranker, "name", None),
        "config": asdict(run.cfg),
        "scores": mean_scores(rows),
        "latency_ms_median": round(statistics.median(times), 2),
        "context_chars_mean": round(statistics.fmean(ctx_chars)),
        "per_question": per_q,
    }
    if top_ans and top_unans:
        out["abstention"] = {
            "auc": auc(top_ans, top_unans),
            "sweep": [abstention_scores(top_ans, top_unans, t) for t in THRESHOLDS],
            "at_default": abstention_scores(top_ans, top_unans, SearchConfig().min_rerank_score),
        }
    return out


def tag_breakdown(result: dict, questions: list[dict]) -> dict[str, dict[str, float]]:
    tags: dict[str, list[float]] = {}
    for pq in result["per_question"]:
        if not pq["answerable"]:
            continue
        for t in pq.get("tags") or ["（なし）"]:
            tags.setdefault(t, []).append(pq["hit@1"])
    return {t: {"n": len(v), "hit@1": round(statistics.fmean(v), 4)} for t, v in sorted(tags.items())}


def evaluate_answers(run: Run, chunks, contexts, comps, questions, llm=None) -> dict:
    """回答まで通して評価する（LLMなしなら抜粋の回答）。"""
    retriever = Retriever(chunks, comps.embedder(run.embedder), contexts, comps.reranker(run.reranker))
    assistant = Assistant(retriever, llm)
    rows = []
    for q in questions:
        r = assistant.ask(q["question"], run.cfg)
        cited_sections = {c.section_id for c in chunks if c.chunk_id in set(r.answer.cited_chunk_ids())}
        rows.append({
            "id": q["id"],
            "answerable": q["answerable"],
            "abstained": r.abstained,
            "fact_hit": all(contains_fact(r.answer.text, f) for f in q["expected"]) if q["answerable"] and not r.abstained else None,
            "cited_gold": bool(cited_sections & set(q["gold"])) if q["answerable"] and not r.abstained else None,
            "grounding_ok": r.grounding.ok if not r.abstained else None,
            "answer": r.answer.text,
            "issues": r.grounding.issues,
        })
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["abstained"]]

    def rate(xs, key):
        vals = [x[key] for x in xs if x[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "run": run.key,
        "answerer": assistant.answerer.name,
        "answerable_n": len(ans),
        "answered": len(answered),
        "fact_hit_rate_over_answerable": round(sum(1 for r in answered if r["fact_hit"]) / len(ans), 4) if ans else None,
        "cited_gold_rate": rate(answered, "cited_gold"),
        "grounding_ok_rate": rate([r for r in rows if not r["abstained"]], "grounding_ok"),
        "unanswerable_abstained": round(sum(1 for r in una if r["abstained"]) / len(una), 4) if una else None,
        "rows": rows,
    }


def fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def write_report(results: list[dict], tags: dict, answers: list[dict], meta: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "runs": results, "tags": tags, "answers": answers}
    (out / "retrieval.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    L = []
    L.append("# 検索の評価結果\n")
    L.append(f"- 実行日時: {meta['run_at']}　/ Shirube {meta['version']}　/ Python {meta['python']}　/ {meta['machine']}")
    L.append(f"- 評価データ: 架空の社内規程 {meta['n_docs']} 文書・質問 {meta['n_questions']} 問（答えられる {meta['n_answerable']} 問・範囲外 {meta['n_unanswerable']} 問）")
    L.append("- 判定の単位は「節」（第◯条・Q◯など）。1位が正解の節なら Hit@1 = 1。")
    L.append("- 注意: 評価データも文脈（data/contexts.json）も開発者側（Claude）が作った小さなセット。部品ごとの効果の比べ方を示すもので、実際の文書での精度を約束するものではない。\n")
    L.append("## 設定ごとの成績（答えられる質問）\n")
    L.append("| 設定 | チャンク数 | Hit@1 | Recall@5 | MRR | nDCG@5 | 上位5件の文字数 | 1問の時間(ms, 中央値) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        s = r["scores"]
        L.append(f"| {r['label']} | {r['n_chunks']} | {fmt(s['hit@1'])} | {fmt(s['recall@5'])} | {fmt(s['mrr'])} | {fmt(s['ndcg@5'])} | {r['context_chars_mean']} | {r['latency_ms_median']:.1f} |")
    L.append("")
    L.append("- 上位5件の文字数: LLMに渡す抜粋の量（平均）。固定長チャンクは1つが複数の節にまたがるため、正解の節と少しでも重なれば当たりとしている（固定長に有利な数え方）。大きいチャンクほど当たりやすい代わりに、LLMに渡す量が増え、引用もあいまいになる。")
    L.append("- 時間は検索だけ（回答の生成は含まない）。リランクありはクロスエンコーダの計算を含む。\n")
    if tags:
        L.append("## 質問の種類ごとの Hit@1\n")
        all_tags = sorted({t for v in tags.values() for t in v})
        L.append("| 設定 | " + " | ".join(f"{t}（{next(iter(tags.values()))[t]['n']}問）" for t in all_tags) + " |")
        L.append("|---|" + "---:|" * len(all_tags))
        label = {r["key"]: r["label"] for r in results}
        for key, v in tags.items():
            L.append(f"| {label[key]} | " + " | ".join(fmt(v[t]["hit@1"]) if t in v else "—" for t in all_tags) + " |")
        L.append("")
    ab = [r for r in results if "abstention" in r]
    if ab:
        L.append("## 範囲外の質問を断れるか（リランクの点数のしきい値）\n")
        L.append("1位のリランクの点数がしきい値未満なら「規程に見つかりません」と答える。AUC は、答えられる質問と範囲外の質問を点数でどれだけ分けられるか（1.0で完全）。\n")
        for r in ab:
            a = r["abstention"]
            L.append(f"### {r['label']}（AUC {a['auc']:.3f}）\n")
            L.append("| しきい値 | 範囲外を正しく断った | 答えられるのに断った |")
            L.append("|---:|---:|---:|")
            for row in a["sweep"]:
                mark = " ← 既定" if abs(row["threshold"] - SearchConfig().min_rerank_score) < 1e-9 else ""
                L.append(f"| {row['threshold']:.2f}{mark} | {row['unanswerable_abstained']:.0%} | {row['answerable_wrongly_abstained']:.0%} |")
            L.append("")
        L.append("しきい値はこの評価データを見て選んだため、実際の文書では調整し直す必要がある。\n")
    if answers:
        L.append("## 回答まで通した評価\n")
        L.append("| 設定 | 回答の作り方 | 回答した数 | 必要な事実を含む割合（答えられる質問のうち） | 正解の節を引用 | 根拠の検証を通過 | 範囲外を断った |")
        L.append("|---|---|---:|---:|---:|---:|---:|")
        label = {r["key"]: r["label"] for r in results}
        for a in answers:
            L.append(f"| {label.get(a['run'], a['run'])} | {a['answerer']} | {a['answered']}/{a['answerable_n']} | {fmt(a['fact_hit_rate_over_answerable'])} | {fmt(a['cited_gold_rate'])} | {fmt(a['grounding_ok_rate'])} | {fmt(a['unanswerable_abstained'])} |")
        L.append("")
        L.append("「extractive」は LLM を使わず、上位の抜粋から質問に近い文をそのまま返す基準の作り方。LLM（Claude）の回答の評価は `--llm anthropic` で実行できる（APIキーが必要）。\n")
    best = max(results, key=lambda r: (r["scores"]["hit@1"], r["scores"]["mrr"]))
    misses = [pq for pq in best["per_question"] if pq["answerable"] and pq["hit@1"] < 1]
    L.append(f"## 一番よい設定（{best['label']}）で1位を外した質問\n")
    if misses:
        qmap = {q["id"]: q for q in meta["questions"]}
        L.append("| id | 質問 | 正解の節 | 1位に出た節 | 正解の順位 |")
        L.append("|---|---|---|---|---:|")
        for pq in misses:
            q = qmap[pq["id"]]
            L.append(f"| {pq['id']} | {q['question']} | {', '.join(q['gold'])} | {pq['top1']} | {pq['first_gold_rank'] or '20位以下'} |")
    else:
        L.append("なし")
    L.append("")
    (out / "retrieval.md").write_text("\n".join(L), encoding="utf-8")

    with (out / "per_question.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "id", "answerable", "top1", "first_gold_rank", "hit@1", "recall@5", "mrr", "top_rerank"])
        for r in results:
            for pq in r["per_question"]:
                w.writerow([r["key"], pq["id"], pq["answerable"], pq["top1"], pq.get("first_gold_rank"), pq.get("hit@1"), pq.get("recall@5"), pq.get("mrr"), pq.get("top_rerank")])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shirube の検索の評価")
    ap.add_argument("--quick", action="store_true", help="重いモデル（Ruri本体・リランク）を使わない")
    ap.add_argument("--only", nargs="*", help="実行する設定のkey")
    ap.add_argument("--llm", default=None, help="回答の評価にLLMを使う（anthropic / azure）。APIキーが必要")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    args = ap.parse_args(argv)

    docs = load_directory(ROOT / "data" / "docs")
    chunk_sets = {
        "structure": chunk_documents(docs, "structure"),
        "fixed": chunk_documents(docs, "fixed", size=300, overlap=60),
        "fixed100": chunk_documents(docs, "fixed", size=100, overlap=20),
    }
    contexts = Contextualizer(None, ContextStore(ROOT / "data" / "contexts.json")).contextualize(docs, chunk_sets["structure"])
    questions = load_questions(ROOT / "data" / "eval" / "questions.jsonl")
    comps = Components(ROOT / ".cache" / "embeddings")

    runs = [r for r in RUNS if (not args.quick or not r.heavy) and (not args.only or r.key in args.only)]
    missing = sorted({r.embedder for r in runs if (r.embedder or "").startswith("static") and not STATIC[int(r.embedder[6:])].exists()})
    if missing:
        # リポジトリには128次元だけを入れている。64・256次元は scripts/build_static_model.py --dims 64 などで作れる
        print(f"モデルがないため飛ばします: {', '.join(missing)}", file=sys.stderr)
        runs = [r for r in runs if r.embedder not in missing]
    results = []
    for run in runs:
        t = time.perf_counter()
        res = evaluate_run(run, chunk_sets[run.chunks], contexts, comps, questions)
        results.append(res)
        s = res["scores"]
        print(f"{run.key:26s} hit@1={s['hit@1']:.3f} recall@5={s['recall@5']:.3f} mrr={s['mrr']:.3f} ndcg@5={s['ndcg@5']:.3f} "
              f"({time.perf_counter() - t:.1f}s)", file=sys.stderr)
    tags = {r["key"]: tag_breakdown(r, questions) for r in results if r["key"] in TAG_RUNS}

    answers = []
    by_key = {r.key: r for r in runs}
    for key in ("hybrid128-ctx-rerank", "hybrid-ruri-ctx-rerank"):
        if key in by_key:
            answers.append(evaluate_answers(by_key[key], chunk_sets["structure"], contexts, comps, questions))
    if args.llm:
        from shirube.llm import make_llm

        llm = make_llm(args.llm)
        if llm is None:
            print("LLMのAPIキーがないため、LLMの回答の評価は飛ばしました", file=sys.stderr)
        else:
            key = "hybrid-ruri-ctx-rerank" if "hybrid-ruri-ctx-rerank" in by_key else runs[-1].key
            answers.append(evaluate_answers(by_key[key], chunk_sets["structure"], contexts, comps, questions, llm))

    meta = {
        "run_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "version": __version__,
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}（CPUのみ）",
        "n_docs": len(docs),
        "n_questions": len(questions),
        "n_answerable": sum(q["answerable"] for q in questions),
        "n_unanswerable": sum(not q["answerable"] for q in questions),
        "questions": questions,
    }
    write_report(results, tags, answers, meta, Path(args.out))
    print(f"書き出しました: {Path(args.out) / 'retrieval.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

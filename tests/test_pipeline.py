import pytest

from shirube.contextual import ContextRecord, ContextStore, Contextualizer, structural_context
from shirube.llm import LLMError, ScriptedLLM
from shirube.pipeline import Assistant, Retriever, SearchConfig
from shirube.rerank import LLMReranker

from .conftest import STATIC_128, KeywordReranker


def test_bm25_with_context_finds_paraphrased_question(chunks, contexts):
    r = Retriever(chunks, None, contexts)
    hits, trace = r.search("テレワークは週に何日まで？", SearchConfig(mode="bm25", rerank=False))
    assert hits[0].chunk.section_id == "remote-work:a3"
    assert trace.bm25 and "bm25" in trace.timings_ms


def test_hybrid_records_every_stage(chunks, contexts, hashing):
    r = Retriever(chunks, hashing, contexts, KeywordReranker({"宿泊": 0.9}))
    hits, trace = r.search("宿泊費の上限", SearchConfig())
    assert trace.bm25 and trace.dense and trace.fused and trace.reranked
    assert hits[0].rerank_score == 0.9
    assert {"bm25", "dense", "rerank"} <= set(trace.timings_ms)


def test_dense_needs_an_embedder(chunks):
    with pytest.raises(ValueError):
        Retriever(chunks, None).search("x", SearchConfig(mode="dense"))


def test_assistant_abstains_when_rerank_score_is_low(chunks, contexts, hashing):
    r = Retriever(chunks, hashing, contexts, KeywordReranker())  # どの候補も0.1
    res = Assistant(r).ask("社員食堂は何時から？")
    assert res.abstained and not res.answer.answerable and res.contact


def test_assistant_uses_llm_and_verifies(chunks, contexts, hashing):
    def reply(system, user):
        assert "S1" in user
        return '{"answerable": true, "answer": [{"text": "一般社員の宿泊費の上限は12,000円です。", "sources": ["S1"]}]}'

    r = Retriever(chunks, hashing, contexts, KeywordReranker({"宿泊": 0.9}))
    res = Assistant(r, ScriptedLLM(reply)).ask("一般社員の宿泊費の上限は？")
    assert not res.abstained and res.grounding.ok
    assert res.answer.cited_chunk_ids()[0] == res.hits[0].chunk.chunk_id


def test_assistant_falls_back_to_extractive_when_llm_fails(chunks, contexts, hashing):
    class Broken:
        name = "broken"

        def complete(self, *a, **k):
            raise LLMError("接続できません")

    r = Retriever(chunks, hashing, contexts, KeywordReranker({"宿泊": 0.9}))
    res = Assistant(r, Broken()).ask("宿泊費の上限は？")
    assert res.answer.generator == "extractive" and "LLMの呼び出しに失敗" in res.answer.missing


def test_llm_reranker_failure_keeps_first_stage_order(chunks, contexts, hashing):
    r = Retriever(chunks, hashing, contexts, LLMReranker(ScriptedLLM("形が違う返事")))
    base, _ = Retriever(chunks, hashing, contexts).search("宿泊費の上限", SearchConfig(rerank=False))
    hits, trace = r.search("宿泊費の上限", SearchConfig())
    assert [h.chunk.chunk_id for h in hits] == [h.chunk.chunk_id for h in base]
    assert trace.notes and not trace.reranked


def test_llm_reranker_orders_by_returned_ids(chunks, contexts, hashing):
    r = Retriever(chunks, hashing, contexts, LLMReranker(ScriptedLLM('{"ids": ["C3", "C1"]}')))
    base, _ = Retriever(chunks, hashing, contexts).search("宿泊費", SearchConfig(rerank=False))
    hits, _ = r.search("宿泊費", SearchConfig())
    assert hits[0].chunk.chunk_id == base[2].chunk.chunk_id and hits[1].chunk.chunk_id == base[0].chunk.chunk_id


def test_contextualizer_cache_llm_and_fallback(docs, chunks, tmp_path):
    store = ContextStore(tmp_path / "ctx.json")
    c = chunks[0]
    doc = next(d for d in docs if d.doc_id == c.doc_id)
    llm = ScriptedLLM("就業規則の冒頭部分。社内ルールの概要。")
    ctx = Contextualizer(llm, store)
    assert ctx.context_for(doc, c) == ("就業規則の冒頭部分。社内ルールの概要。", "llm")
    assert ctx.context_for(doc, c)[1] == "cache" and len(llm.calls) == 1
    store.save()
    assert ContextStore(tmp_path / "ctx.json").get(c).context.startswith("就業規則")

    class Broken:
        name = "broken"

        def complete(self, *a, **k):
            raise LLMError("x")

    assert Contextualizer(Broken(), ContextStore()).context_for(doc, c) == (structural_context(c), "structure")


def test_saved_contexts_cover_every_chunk(chunks):
    store = ContextStore(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "contexts.json")
    assert all(isinstance(store.get(c), ContextRecord) for c in chunks)


@pytest.mark.skipif(not STATIC_128.exists(), reason="静的埋め込みのモデルがない")
def test_static_embedder_finds_paraphrase(chunks, contexts):
    from shirube.embeddings import StaticEmbedder

    r = Retriever(chunks, StaticEmbedder(STATIC_128), contexts)
    hits, _ = r.search("家で仕事をするときの手当", SearchConfig(mode="dense", rerank=False))
    assert "remote-work:a6" in [h.chunk.section_id for h in hits[:3]]

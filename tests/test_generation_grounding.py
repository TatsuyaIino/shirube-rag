import pytest

from shirube.generation import ExtractiveAnswerer, LLMAnswerer, build_user_prompt, parse_llm_answer
from shirube.grounding import verify
from shirube.llm import LLMError, ScriptedLLM


def _pick(chunks, *ids):
    by = {c.chunk_id: c for c in chunks}
    return [by[i] for i in ids]


def test_prompt_labels_map_to_chunk_ids(chunks):
    srcs = _pick(chunks, "travel:a6", "travel:a7")
    prompt, labels = build_user_prompt("ホテル代は？", srcs)
    assert labels == {"S1": "travel:a6", "S2": "travel:a7"}
    assert '<source id="S1"' in prompt and "<question>" in prompt


def test_parse_answer_accepts_code_fences_and_marks_unknown_labels():
    raw = '```json\n{"answerable": true, "answer": [{"text": "上限は12,000円です。", "sources": ["S1", "S9"]}], "missing": ""}\n```'
    ans = parse_llm_answer(raw, {"S1": "travel:a6"}, "test")
    assert ans.answerable and ans.sentences[0].chunk_ids == ["travel:a6", "?S9"]


def test_unanswerable_reply():
    ans = parse_llm_answer('{"answerable": false, "answer": [], "missing": "社員食堂の規程がない"}', {}, "test")
    assert not ans.answerable and ans.missing


def test_llm_answerer_retries_once_on_broken_json(chunks):
    llm = ScriptedLLM(["これはJSONではありません", '{"answerable": true, "answer": [{"text": "12,000円です。", "sources": ["S1"]}]}'])
    ans = LLMAnswerer(llm).answer("ホテル代は？", _pick(chunks, "travel:a6"))
    assert ans.answerable and len(llm.calls) == 2


def test_llm_answerer_gives_up_after_retry(chunks):
    llm = ScriptedLLM(["だめ", "まだだめ"])
    with pytest.raises(LLMError):
        LLMAnswerer(llm).answer("ホテル代は？", _pick(chunks, "travel:a6"))


def test_grounding_passes_supported_answer(chunks):
    srcs = _pick(chunks, "travel:a6")
    ans = parse_llm_answer('{"answerable": true, "answer": [{"text": "一般社員の大阪市での宿泊費の上限は12,000円です。", "sources": ["S1"]}]}', {"S1": "travel:a6"}, "t")
    rep = verify(ans, srcs)
    assert rep.ok, rep.issues


def test_grounding_flags_numbers_not_in_source(chunks):
    srcs = _pick(chunks, "travel:a6")
    ans = parse_llm_answer('{"answerable": true, "answer": [{"text": "宿泊費の上限は15,000円です。", "sources": ["S1"]}]}', {"S1": "travel:a6"}, "t")
    rep = verify(ans, srcs)
    assert not rep.ok and any("15000円" in i for i in rep.issues)


def test_grounding_flags_missing_and_unknown_citations(chunks):
    srcs = _pick(chunks, "travel:a6")
    ans = parse_llm_answer('{"answerable": true, "answer": [{"text": "上限があります。", "sources": []}, {"text": "上限があります。", "sources": ["S7"]}]}', {"S1": "travel:a6"}, "t")
    issues = verify(ans, srcs).issues
    assert any("引用がありません" in i for i in issues) and any("検索結果にない引用" in i for i in issues)


def test_extractive_answer_shows_table_header(chunks):
    ans = ExtractiveAnswerer().answer("一般社員の宿泊費の上限は？", _pick(chunks, "travel:a6"))
    assert ans.answerable and "| 区分 |" in ans.sentences[0].text
    assert verify(ans, _pick(chunks, "travel:a6")).ok

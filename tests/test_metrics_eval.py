import json

from evals.metrics import abstention_scores, auc, hit_at, ndcg_at, recall_at, reciprocal_rank
from evals.run_eval import contains_fact, main


def test_metrics_on_a_toy_ranking():
    ranked = [{"x"}, {"a"}, {"y"}, {"b"}]
    gold = {"a", "b"}
    assert hit_at(ranked, gold, 1) == 0 and hit_at(ranked, gold, 2) == 1
    assert recall_at(ranked, gold, 2) == 0.5 and recall_at(ranked, gold, 4) == 1.0
    assert reciprocal_rank(ranked, gold) == 0.5
    assert 0 < ndcg_at(ranked, gold, 5) < 1
    assert ndcg_at([{"a"}, {"b"}], gold, 5) == 1.0


def test_same_section_is_counted_once():
    assert ndcg_at([{"a"}, {"a"}], {"a", "b"}, 5) < 1.0


def test_abstention_and_auc():
    assert abstention_scores([0.9, 0.8], [0.1, 0.5], 0.4) == {"threshold": 0.4, "unanswerable_abstained": 0.5, "answerable_wrongly_abstained": 0.0}
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0


def test_contains_fact_ignores_commas_and_width():
    assert contains_fact("上限は１２，０００円です", "12,000円")


def test_eval_runs_end_to_end(tmp_path):
    assert main(["--quick", "--only", "fixed-bm25", "struct-bm25-ctx", "--out", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "retrieval.json").read_text(encoding="utf-8"))
    assert [r["key"] for r in data["runs"]] == ["fixed-bm25", "struct-bm25-ctx"]
    assert (tmp_path / "retrieval.md").exists()

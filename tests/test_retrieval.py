import math

import pytest

pytest.importorskip("faiss")
pytest.importorskip("sentence_transformers")

from evaluate import mrr, ndcg_at_k, precision_at_k, recall_at_k  # noqa: E402
from retriever import FeedbackStore, HybridRetriever  # noqa: E402


def test_metrics():
    results = [["a", "b", "c"]]
    relevant = [{"b"}]
    assert mrr(results, relevant) == 0.5
    assert recall_at_k(results, relevant, 3) == 1.0
    assert precision_at_k(results, relevant, 3) == pytest.approx(1 / 3)
    assert ndcg_at_k(results, relevant, 3) == pytest.approx(1 / math.log2(3))


def test_reciprocal_rank_fusion():
    retriever = HybridRetriever.__new__(HybridRetriever)  # skip the model download
    retriever.rrf_k = 60
    fused = retriever._reciprocal_rank_fusion([(1, 9.0), (2, 8.0)], [(2, 0.9), (3, 0.8)], top_k=3)
    assert [doc for doc, _ in fused] == [2, 1, 3]


def test_preference_pairs(tmp_path):
    store = FeedbackStore(str(tmp_path / "feedback.jsonl"))
    store.add("q", ["1"], "good", 5)
    store.add("q", ["1"], "bad", 1)
    assert store.get_preference_pairs() == [{"query": "q", "chosen": "good", "rejected": "bad"}]

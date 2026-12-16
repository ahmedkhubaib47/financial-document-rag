from pathlib import Path

from finrag.chunking import chunk_corpus
from finrag.documents import load_corpus
from finrag.evaluation import (
    LabeledQuery,
    abstention_sweep,
    evaluate_retrieval,
    load_labeled_queries,
)
from finrag.retrievers import make_retriever

ROOT = Path(__file__).resolve().parents[1]


def _index(retriever="tfidf", strategy="sentence"):
    docs = load_corpus(ROOT / "data" / "sample")
    return make_retriever(retriever).fit(chunk_corpus(docs, strategy=strategy))


def test_labeled_query_files_load_with_sections_and_unanswerable():
    for name in ("queries.json", "queries_edgar.json"):
        queries = load_labeled_queries(ROOT / "data" / "eval" / name)
        assert sum(q.answerable for q in queries) >= 20
        assert sum(not q.answerable for q in queries) >= 5
        assert all(q.relevant_sections for q in queries if q.answerable)


def test_metrics_exclude_unanswerable_and_section_level_is_stricter():
    queries = load_labeled_queries(ROOT / "data" / "eval" / "queries.json")
    index = _index()
    doc_metrics = evaluate_retrieval(index, queries, level="document")
    section_metrics = evaluate_retrieval(index, queries, level="section")
    assert doc_metrics.n_queries == 36
    assert doc_metrics.n_unanswerable == 8
    assert section_metrics.recall_at_k[5] <= doc_metrics.recall_at_k[5] + 1e-9
    assert 0.0 <= section_metrics.ndcg_at_k[5] <= 1.0
    assert section_metrics.hit_rate_at_k[1] <= section_metrics.hit_rate_at_k[10]


def test_all_retrievers_and_strategies_evaluate():
    queries = load_labeled_queries(ROOT / "data" / "eval" / "queries.json")
    for strategy in ("fixed", "sentence", "section"):
        for retriever in ("tfidf", "bm25", "hybrid"):
            metrics = evaluate_retrieval(
                _index(retriever, strategy), queries, level="section"
            )
            assert metrics.recall_at_k[10] >= 0.5, (strategy, retriever)


def test_abstention_sweep_coverage_decreases_with_threshold():
    queries = load_labeled_queries(ROOT / "data" / "eval" / "queries.json")
    points = abstention_sweep(_index(), queries)
    coverages = [p.coverage for p in points]
    assert coverages == sorted(coverages, reverse=True)
    assert points[0].coverage > 0.8
    assert points[-1].coverage == 0.0
    assert points[-1].unanswerable_abstention_rate == 1.0


def test_unanswerable_only_queries_raise():
    import pytest

    with pytest.raises(ValueError):
        evaluate_retrieval(_index(), [LabeledQuery("q?", answerable=False)])

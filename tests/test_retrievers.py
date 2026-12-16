import pytest

from finrag.chunking import Chunk
from finrag.retrievers import BM25Index, HybridIndex, make_retriever, tokenize


def _chunk(doc_id, text, position=0, section=""):
    return Chunk(chunk_id=f"{doc_id}::{position}", doc_id=doc_id, title=doc_id,
                 text=text, position=position, section=section)


CHUNKS = [
    _chunk("capital", "The CET1 capital ratio was 11.8 percent at year-end.", 0),
    _chunk("liquidity", "High-quality liquid assets totaled 9.7 billion dollars.", 1),
    _chunk("fraud", "Real-time monitoring scores card transactions for fraud risk.", 2),
    _chunk("capital-2", "Capital planning targets a CET1 ratio through the cycle.", 3),
]


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is the CET1 ratio?") == ["cet1", "ratio"]


def test_bm25_ranks_exact_term_matches_first():
    index = BM25Index().fit(CHUNKS)
    results = index.search("CET1 capital ratio", top_k=2)
    assert results[0].chunk.doc_id in {"capital", "capital-2"}
    assert results[0].score > results[1].score > 0
    assert index.vocabulary_size > 10


def test_bm25_rare_terms_outweigh_common_terms():
    chunks = CHUNKS + [_chunk("common", "The ratio ratio ratio of things.", 4)]
    index = BM25Index().fit(chunks)
    results = index.search("CET1 ratio", top_k=3)
    assert results[0].chunk.doc_id != "common"


def test_bm25_no_match_and_unfitted():
    index = BM25Index().fit(CHUNKS)
    assert index.search("xylophone zebra") == []
    with pytest.raises(RuntimeError):
        BM25Index().search("capital")
    with pytest.raises(ValueError):
        BM25Index().fit([])
    with pytest.raises(ValueError):
        BM25Index(k1=0)
    with pytest.raises(ValueError):
        BM25Index(b=1.5)


def test_hybrid_fuses_both_rankings_with_bounded_scores():
    index = HybridIndex().fit(CHUNKS)
    results = index.search("CET1 capital ratio year-end", top_k=3)
    assert results[0].chunk.doc_id == "capital"
    assert all(0 < r.score <= 1.0 for r in results)
    assert index.size == len(CHUNKS)


def test_hybrid_unfitted_and_no_match():
    with pytest.raises(RuntimeError):
        HybridIndex().search("capital")
    index = HybridIndex().fit(CHUNKS)
    assert index.search("xylophone zebra") == []


def test_make_retriever_factory():
    assert isinstance(make_retriever("bm25"), BM25Index)
    assert isinstance(make_retriever("hybrid"), HybridIndex)
    with pytest.raises(ValueError):
        make_retriever("dense")

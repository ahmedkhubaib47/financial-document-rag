from pathlib import Path

from finrag.evaluation import evaluate_retrieval, load_labeled_queries
from finrag.grounding import verify_grounding
from finrag.index import SearchResult
from finrag.chunking import Chunk

ROOT = Path(__file__).resolve().parents[1]


def test_retrieval_finds_relevant_documents(pipeline):
    queries = load_labeled_queries(ROOT / "data" / "eval" / "queries.json")
    metrics = evaluate_retrieval(pipeline.index, queries, ks=(1, 3, 5))
    assert metrics.recall_at_k[3] >= 0.8
    assert metrics.mean_reciprocal_rank >= 0.7


def test_answer_is_cited_and_grounded(pipeline):
    response = pipeline.query("What was the CET1 ratio at year-end?")
    assert not response.abstained
    assert "meridian-bancorp-capital-liquidity" in response.citations
    assert "11.8 percent" in response.answer
    assert response.grounding.groundedness == 1.0
    assert response.grounding.unsupported == []


def test_unrelated_question_abstains(pipeline):
    response = pipeline.query("What is the capital city of France and its population?")
    assert response.abstained
    assert response.citations == []


def test_grounding_flags_fabricated_claim():
    chunk = Chunk(
        chunk_id="doc::0",
        doc_id="doc",
        title="Doc",
        text="The CET1 ratio was 11.8 percent at year-end.",
        position=0,
    )
    passages = [SearchResult(chunk=chunk, score=0.9)]
    fabricated = "The bank acquired three competitors in 2025 for cash. [doc]"
    report = verify_grounding(fabricated, passages)
    assert report.cited_sentences == 1
    assert report.supported_sentences == 0
    assert report.groundedness == 0.0

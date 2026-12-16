from pathlib import Path

from finrag.benchmark import benchmark_retriever, replicate_chunks
from finrag.chunking import chunk_corpus
from finrag.cli import main
from finrag.documents import load_corpus

ROOT = Path(__file__).resolve().parents[1]


def test_cli_query_and_evaluate(capsys):
    assert main(["query", "What was the CET1 ratio?", "--corpus", str(ROOT / "data/sample"),
                 "--retriever", "hybrid", "--chunking", "section"]) == 0
    out = capsys.readouterr().out
    assert "11.8 percent" in out
    assert main(["evaluate", "--corpus", str(ROOT / "data/sample"),
                 "--queries", str(ROOT / "data/eval/queries.json"),
                 "--retriever", "bm25"]) == 0
    assert "mean_reciprocal_rank" in capsys.readouterr().out


def test_benchmark_and_replication():
    docs = load_corpus(ROOT / "data" / "sample")
    chunks = chunk_corpus(docs)
    replicated = replicate_chunks(chunks, 100)
    assert len(replicated) == 100
    assert len({c.chunk_id for c in replicated}) == 100
    result = benchmark_retriever("bm25", chunks, ["CET1 ratio?", "fraud monitoring?"], repeats=1)
    assert result.n_chunks == len(chunks)
    assert result.query_p95_ms >= result.query_p50_ms > 0
    assert result.queries_per_second > 0

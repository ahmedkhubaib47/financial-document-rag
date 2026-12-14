"""Evaluate retrieval quality and answer groundedness on the sample corpus.

Usage:
    python scripts/run_evaluation.py

Writes results/evaluation.json and prints a summary table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finrag.evaluation import evaluate_retrieval, load_labeled_queries  # noqa: E402
from finrag.pipeline import RAGPipeline  # noqa: E402


def main() -> None:
    pipeline = RAGPipeline()
    stats = pipeline.ingest_directory(ROOT / "data" / "sample")
    queries = load_labeled_queries(ROOT / "data" / "eval" / "queries.json")
    metrics = evaluate_retrieval(pipeline.index, queries, ks=(1, 3, 5))

    groundedness_scores: list[float] = []
    abstentions = 0
    examples = []
    for query in queries:
        response = pipeline.query(query.question, top_k=5)
        groundedness_scores.append(response.grounding.groundedness)
        abstentions += int(response.abstained)
        examples.append(
            {
                "question": query.question,
                "answer": response.answer,
                "citations": response.citations,
                "groundedness": response.grounding.groundedness,
            }
        )

    report = {
        "corpus": stats,
        "redactions_at_ingestion": pipeline.redaction_counts,
        "retrieval": {
            "n_queries": metrics.n_queries,
            "recall_at_k": {str(k): round(v, 4) for k, v in metrics.recall_at_k.items()},
            "mean_reciprocal_rank": round(metrics.mean_reciprocal_rank, 4),
            "mean_top1_score": round(metrics.mean_top1_score, 4),
        },
        "generation": {
            "mean_groundedness": round(sum(groundedness_scores) / len(groundedness_scores), 4),
            "abstentions": abstentions,
        },
        "examples": examples,
    }
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "evaluation.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Corpus: {stats['documents']} documents, {stats['chunks']} chunks")
    print(f"Redactions at ingestion: {pipeline.redaction_counts}")
    for k, value in metrics.recall_at_k.items():
        print(f"Recall@{k}: {value:.3f}")
    print(f"MRR: {metrics.mean_reciprocal_rank:.3f}")
    print(f"Mean groundedness: {report['generation']['mean_groundedness']:.3f}")
    print(f"Abstentions: {abstentions}/{len(queries)}")
    print(f"Wrote {output_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Retrieval evaluation against a labeled query set."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .index import TfidfIndex


@dataclass(frozen=True)
class LabeledQuery:
    question: str
    relevant_doc_ids: list[str]


@dataclass(frozen=True)
class RetrievalMetrics:
    n_queries: int
    recall_at_k: dict[int, float]
    mean_reciprocal_rank: float
    mean_top1_score: float


def load_labeled_queries(path: str | Path) -> list[LabeledQuery]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        LabeledQuery(question=item["question"], relevant_doc_ids=item["relevant_doc_ids"])
        for item in raw
    ]


def evaluate_retrieval(
    index: TfidfIndex,
    queries: list[LabeledQuery],
    ks: tuple[int, ...] = (1, 3, 5),
) -> RetrievalMetrics:
    """Compute document-level recall@k and MRR.

    A retrieved chunk counts as a hit when its document is labeled relevant
    for the query; duplicate chunks from one document count once.
    """
    if not queries:
        raise ValueError("At least one labeled query is required")
    max_k = max(ks)
    recall_sums = {k: 0.0 for k in ks}
    reciprocal_rank_sum = 0.0
    top1_scores: list[float] = []

    for query in queries:
        results = index.search(query.question, top_k=max_k * 3)
        ranked_docs: list[str] = []
        for result in results:
            if result.chunk.doc_id not in ranked_docs:
                ranked_docs.append(result.chunk.doc_id)
        relevant = set(query.relevant_doc_ids)
        for k in ks:
            hits = len(relevant & set(ranked_docs[:k]))
            recall_sums[k] += hits / len(relevant) if relevant else 0.0
        for rank, doc_id in enumerate(ranked_docs, start=1):
            if doc_id in relevant:
                reciprocal_rank_sum += 1.0 / rank
                break
        top1_scores.append(results[0].score if results else 0.0)

    n = len(queries)
    return RetrievalMetrics(
        n_queries=n,
        recall_at_k={k: recall_sums[k] / n for k in ks},
        mean_reciprocal_rank=reciprocal_rank_sum / n,
        mean_top1_score=sum(top1_scores) / n,
    )

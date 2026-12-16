"""Retrieval evaluation, abstention analysis, and labeled query sets.

Relevance can be judged at two granularities:

``document``
    A retrieved chunk is a hit when its document is labeled relevant.
``section``
    A hit additionally requires the chunk's section to be one of the
    labeled relevant sections (when sections are labeled). This is the
    stricter and more informative level for chunking comparisons, since
    document-level recall saturates quickly on small corpora.

Labeled queries may also be *unanswerable* (``answerable: false``, no
relevant documents): questions whose answer is not in the corpus. They
are excluded from recall/MRR and used to measure abstention behaviour —
a good system should decline them rather than answer from an
irrelevant passage.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .chunking import Chunk
from .generation import ExtractiveAnswerBackend
from .index import SearchResult


class Retriever(Protocol):
    """Structural interface shared by TF-IDF, BM25 and hybrid indexes."""

    @property
    def size(self) -> int: ...

    def fit(self, chunks: list[Chunk]) -> "Retriever": ...

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]: ...


@dataclass(frozen=True)
class LabeledQuery:
    question: str
    relevant_doc_ids: list[str] = field(default_factory=list)
    relevant_sections: list[str] = field(default_factory=list)
    answerable: bool = True
    category: str = ""


@dataclass(frozen=True)
class RetrievalMetrics:
    n_queries: int  # answerable queries scored
    n_unanswerable: int
    recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    hit_rate_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    mean_reciprocal_rank: float
    mean_top1_score: float


def load_labeled_queries(path: str | Path) -> list[LabeledQuery]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    queries = []
    for item in raw:
        relevant = item.get("relevant_doc_ids", [])
        queries.append(
            LabeledQuery(
                question=item["question"],
                relevant_doc_ids=relevant,
                relevant_sections=item.get("relevant_sections", []),
                answerable=item.get("answerable", bool(relevant)),
                category=item.get("category", ""),
            )
        )
    return queries


def _relevant_units(query: LabeledQuery, level: str) -> set[tuple[str, str]]:
    if level == "section" and query.relevant_sections:
        return {(doc, section) for doc in query.relevant_doc_ids for section in query.relevant_sections}
    return {(doc, "") for doc in query.relevant_doc_ids}


def _chunk_unit(chunk: Chunk, query: LabeledQuery, level: str) -> tuple[str, str]:
    if level == "section" and query.relevant_sections:
        return (chunk.doc_id, chunk.section)
    return (chunk.doc_id, "")


def ranked_units(
    index: Retriever, query: LabeledQuery, level: str = "document", depth: int = 50
) -> tuple[list[tuple[str, str]], list[SearchResult]]:
    """Deduplicated ranked relevance units for one query, plus raw results."""
    results = index.search(query.question, top_k=depth)
    units: list[tuple[str, str]] = []
    for result in results:
        unit = _chunk_unit(result.chunk, query, level)
        if unit not in units:
            units.append(unit)
    return units, results


def evaluate_retrieval(
    index: Retriever,
    queries: list[LabeledQuery],
    ks: tuple[int, ...] = (1, 3, 5, 10),
    level: str = "document",
) -> RetrievalMetrics:
    """Compute recall/precision/hit-rate/nDCG@k and MRR over labeled queries.

    Duplicate chunks from one relevance unit count once. Unanswerable
    queries are excluded from the averages and reported separately.
    """
    if level not in ("document", "section"):
        raise ValueError("level must be 'document' or 'section'")
    answerable = [q for q in queries if q.answerable and q.relevant_doc_ids]
    if not answerable:
        raise ValueError("At least one answerable labeled query is required")
    recall_sums = {k: 0.0 for k in ks}
    precision_sums = {k: 0.0 for k in ks}
    hit_sums = {k: 0.0 for k in ks}
    ndcg_sums = {k: 0.0 for k in ks}
    reciprocal_rank_sum = 0.0
    top1_scores: list[float] = []

    for query in answerable:
        units, results = ranked_units(index, query, level=level, depth=max(ks) * 5)
        relevant = _relevant_units(query, level)
        gains = [1.0 if unit in relevant else 0.0 for unit in units]
        for k in ks:
            hits = sum(gains[:k])
            recall_sums[k] += hits / len(relevant)
            precision_sums[k] += hits / k
            hit_sums[k] += 1.0 if hits else 0.0
            dcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(gains[:k], start=1))
            ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
            ndcg_sums[k] += dcg / ideal if ideal else 0.0
        for rank, gain in enumerate(gains, start=1):
            if gain:
                reciprocal_rank_sum += 1.0 / rank
                break
        top1_scores.append(results[0].score if results else 0.0)

    n = len(answerable)
    return RetrievalMetrics(
        n_queries=n,
        n_unanswerable=len(queries) - n,
        recall_at_k={k: recall_sums[k] / n for k in ks},
        precision_at_k={k: precision_sums[k] / n for k in ks},
        hit_rate_at_k={k: hit_sums[k] / n for k in ks},
        ndcg_at_k={k: ndcg_sums[k] / n for k in ks},
        mean_reciprocal_rank=reciprocal_rank_sum / n,
        mean_top1_score=sum(top1_scores) / n,
    )


@dataclass(frozen=True)
class AbstentionPoint:
    """One confidence threshold's coverage/accuracy trade-off."""

    threshold: float
    coverage: float  # fraction of answerable queries answered
    accuracy_answered: float  # of answered answerable, fraction whose cited
    # passages include the labeled relevant document/section
    unanswerable_abstention_rate: float  # fraction of unanswerable correctly declined
    n_answered: int


def abstention_sweep(
    index: Retriever,
    queries: list[LabeledQuery],
    thresholds: list[float] | None = None,
    top_k: int = 5,
) -> list[AbstentionPoint]:
    """Sweep the extractive backend's ``min_score`` confidence threshold.

    For each threshold the full retrieve-then-answer step is replayed:
    the backend abstains when no passage scores at or above the
    threshold (or no retrieved sentence overlaps the question enough).
    *Coverage* is the share of answerable queries answered;
    *accuracy* is the share of those answers whose cited passages
    include the labeled relevant document and section (document only
    when no section is labeled); the unanswerable abstention rate is the
    share of out-of-corpus questions correctly declined. Note the
    extractive backend's groundedness is 1.0 by construction (answers
    are verbatim cited sentences), so retrieval confidence — not
    groundedness — is the operative abstention signal here.

    Default thresholds are quantiles of the observed top-1 scores, so
    the sweep adapts to each retriever's score scale (TF-IDF cosine,
    raw BM25, and RRF scores are not comparable in absolute terms).
    """
    answerable = [q for q in queries if q.answerable and q.relevant_doc_ids]
    unanswerable = [q for q in queries if not q.answerable]
    passages_by_query = [(q, index.search(q.question, top_k=top_k)) for q in queries]
    if thresholds is None:
        top1 = sorted(results[0].score if results else 0.0 for _, results in passages_by_query)
        if not top1:
            return []
        picks = {0.0}
        for quantile in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95):
            picks.add(top1[min(len(top1) - 1, int(quantile * len(top1)))])
        picks.add(top1[-1] * 1.01 + 1e-9)  # abstain-on-everything endpoint
        thresholds = sorted(picks)

    points: list[AbstentionPoint] = []
    for threshold in thresholds:
        backend = ExtractiveAnswerBackend(min_score=threshold)
        answered = correct = 0
        declined_unanswerable = 0
        for query, passages in passages_by_query:
            generated = backend.generate(query.question, passages)
            if query.answerable and query.relevant_doc_ids:
                if not generated.abstained:
                    answered += 1
                    cited = set(generated.citations)
                    if any(
                        p.chunk.doc_id in cited
                        and p.chunk.doc_id in query.relevant_doc_ids
                        and (
                            not query.relevant_sections
                            or p.chunk.section in query.relevant_sections
                        )
                        for p in passages
                    ):
                        correct += 1
            elif generated.abstained:
                declined_unanswerable += 1
        points.append(
            AbstentionPoint(
                threshold=threshold,
                coverage=answered / len(answerable) if answerable else 0.0,
                accuracy_answered=correct / answered if answered else 0.0,
                unanswerable_abstention_rate=(
                    declined_unanswerable / len(unanswerable) if unanswerable else 0.0
                ),
                n_answered=answered,
            )
        )
    return points

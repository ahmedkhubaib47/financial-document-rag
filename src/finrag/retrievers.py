"""BM25 and hybrid (TF-IDF + BM25) retrievers.

All retrievers expose the same contract as
:class:`finrag.index.TfidfIndex`: ``fit(chunks)`` once, then ranked
``search(query, top_k)`` returning :class:`finrag.index.SearchResult`
objects. That makes retriever choice a configuration detail of the
pipeline and lets the evaluation harness compare them on identical
chunk sets.

BM25 is implemented here in pure Python/NumPy (Okapi BM25 with the
non-negative Robertson/Spärck Jones IDF variant) so the project needs
no additional dependency. The hybrid retriever fuses the TF-IDF and
BM25 rankings with reciprocal rank fusion (RRF), which combines
rankings without having to calibrate two very different score scales.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from .chunking import Chunk
from .index import SearchResult, TfidfIndex

_TOKEN = re.compile(r"[a-z0-9]+")

# Compact English stopword list (function words only; financial terms such
# as "risk", "capital" or "rate" are deliberately kept).
STOPWORDS = frozenset(
    """
    a an and are as at be been but by for from has have if in into is it its
    of on or that the their this to was were will with would can could may
    might shall should do does did done what which who whom when where why
    how all any both each few more most other some such no nor not only own
    same so than too very just also over under between through during before
    after above below up down out off again further then once here there
    """.split()
)

RETRIEVERS = ("tfidf", "bm25", "hybrid")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with stopwords removed."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """Okapi BM25 search over document chunks (inverted index)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._idf: dict[str, float] = {}
        self._doc_lengths: np.ndarray | None = None
        self._avgdl = 0.0

    def fit(self, chunks: list[Chunk]) -> "BM25Index":
        if not chunks:
            raise ValueError("Cannot build an index over zero chunks")
        self._chunks = list(chunks)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(len(chunks), dtype=float)
        # Cache token counts by text: corpora often contain duplicate or
        # near-duplicate passages, and tokenization dominates fit time.
        counts_cache: dict[str, Counter] = {}
        for idx, chunk in enumerate(self._chunks):
            counts = counts_cache.get(chunk.text)
            if counts is None:
                counts = Counter(tokenize(chunk.text))
                counts_cache[chunk.text] = counts
            lengths[idx] = sum(counts.values())
            for term, tf in counts.items():
                postings[term].append((idx, tf))
        n_docs = len(chunks)
        self._postings = {
            term: (
                np.fromiter((i for i, _ in docs), dtype=int, count=len(docs)),
                np.fromiter((tf for _, tf in docs), dtype=float, count=len(docs)),
            )
            for term, docs in postings.items()
        }
        # Non-negative IDF variant: rare terms get large positive weights,
        # terms in more than half the corpus approach zero rather than
        # going negative.
        self._idf = {
            term: math.log(1.0 + (n_docs - len(docs[0]) + 0.5) / (len(docs[0]) + 0.5))
            for term, docs in self._postings.items()
        }
        self._doc_lengths = lengths
        self._avgdl = float(lengths.mean()) if n_docs else 0.0
        return self

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def vocabulary_size(self) -> int:
        return len(self._postings)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return the ``top_k`` highest-scoring chunks for ``query``.

        Scores are raw BM25 scores (unbounded, typically 0-30 on these
        corpora); only chunks sharing at least one query term are returned.
        """
        if self._doc_lengths is None:
            raise RuntimeError("Index has not been fitted; call fit() first")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        terms = [t for t in tokenize(query) if t in self._postings]
        if not terms:
            return []
        scores = np.zeros(len(self._chunks), dtype=float)
        length_norm = 1.0 - self.b + self.b * (self._doc_lengths / self._avgdl)
        for term in terms:
            doc_idx, tf = self._postings[term]
            scores[doc_idx] += self._idf[term] * (tf * (self.k1 + 1.0)) / (
                tf + self.k1 * length_norm[doc_idx]
            )
        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(chunk=self._chunks[i], score=float(scores[i]))
            for i in ranked
            if scores[i] > 0.0
        ]


class HybridIndex:
    """Reciprocal-rank fusion of TF-IDF cosine and BM25 rankings.

    Each component retriever contributes ``1 / (rrf_k + rank)`` per chunk
    (rank starting at 1). Scores are rescaled by the maximum attainable
    value, ``n_retrievers / (rrf_k + 1)``, so fused scores lie in (0, 1]
    and remain comparable to the abstention thresholds used for TF-IDF.
    """

    def __init__(self, rrf_k: int = 60, candidate_depth: int = 50):
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1")
        self.rrf_k = rrf_k
        self.candidate_depth = candidate_depth
        self.tfidf = TfidfIndex()
        self.bm25 = BM25Index()
        self._size = 0

    def fit(self, chunks: list[Chunk]) -> "HybridIndex":
        if not chunks:
            raise ValueError("Cannot build an index over zero chunks")
        self.tfidf.fit(chunks)
        self.bm25.fit(chunks)
        self._size = len(chunks)
        return self

    @property
    def size(self) -> int:
        return self._size

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if self._size == 0:
            raise RuntimeError("Index has not been fitted; call fit() first")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        depth = min(self._size, max(self.candidate_depth, top_k))
        fused: dict[str, float] = {}
        chunks_by_id: dict[str, Chunk] = {}
        for retriever in (self.tfidf, self.bm25):
            for rank, result in enumerate(retriever.search(query, top_k=depth), start=1):
                fused[result.chunk.chunk_id] = fused.get(result.chunk.chunk_id, 0.0) + 1.0 / (
                    self.rrf_k + rank
                )
                chunks_by_id[result.chunk.chunk_id] = result.chunk
        if not fused:
            return []
        scale = (self.rrf_k + 1) / 2.0  # max raw score is 2 / (rrf_k + 1)
        ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            SearchResult(chunk=chunks_by_id[chunk_id], score=score * scale)
            for chunk_id, score in ranked
        ]


def make_retriever(name: str):
    """Construct a retriever by name: ``tfidf``, ``bm25`` or ``hybrid``."""
    if name == "tfidf":
        return TfidfIndex()
    if name == "bm25":
        return BM25Index()
    if name == "hybrid":
        return HybridIndex()
    raise ValueError(f"Unknown retriever {name!r}; expected one of {RETRIEVERS}")

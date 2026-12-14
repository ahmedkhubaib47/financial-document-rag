"""TF-IDF vector index over document chunks.

TF-IDF keeps the demonstration fully self-contained (no embedding API keys,
no model downloads) while exercising the same retrieval contract a dense
embedding index would: ``fit`` once, then ranked ``search`` by cosine
similarity. Swapping in a dense encoder only requires replacing
``TfidfIndex`` with another class exposing the same two methods.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunking import Chunk


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class TfidfIndex:
    """Cosine-similarity search over chunk TF-IDF vectors."""

    def __init__(self, max_features: int = 20000, ngram_range: tuple[int, int] = (1, 2)):
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
        )
        self._chunks: list[Chunk] = []
        self._matrix = None

    def fit(self, chunks: list[Chunk]) -> "TfidfIndex":
        if not chunks:
            raise ValueError("Cannot build an index over zero chunks")
        self._chunks = list(chunks)
        self._matrix = self._vectorizer.fit_transform([c.text for c in self._chunks])
        return self

    @property
    def size(self) -> int:
        return len(self._chunks)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return the ``top_k`` highest-scoring chunks for ``query``."""
        if self._matrix is None:
            raise RuntimeError("Index has not been fitted; call fit() first")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query_vector = self._vectorizer.transform([query])
        if query_vector.nnz == 0:
            return []
        scores = cosine_similarity(query_vector, self._matrix).ravel()
        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(chunk=self._chunks[i], score=float(scores[i]))
            for i in ranked
            if scores[i] > 0.0
        ]

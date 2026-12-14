"""Grounded answer generation.

The default backend is extractive: it composes an answer exclusively from
sentences in the retrieved passages and attaches an inline citation to each
sentence. That makes unsupported claims structurally difficult and keeps the
demonstration runnable without any external LLM API key.

A hosted LLM can be substituted by implementing :class:`AnswerBackend`
(``generate(question, passages) -> GeneratedAnswer``). Any such backend
should be paired with :mod:`finrag.grounding`, which verifies that cited
claims are actually supported by the retrieved text before an answer is
returned to a user.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .chunking import split_sentences
from .index import SearchResult

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "is",
    "are", "was", "were", "what", "how", "did", "does", "do", "at", "by",
    "with", "from", "as", "it", "its", "that", "this", "be", "has", "have",
}

ABSTENTION = (
    "I could not find enough relevant information in the indexed documents "
    "to answer that question."
)


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    citations: list[str]
    abstained: bool = False


class AnswerBackend(Protocol):
    """Interface for pluggable answer-generation backends."""

    def generate(self, question: str, passages: list[SearchResult]) -> GeneratedAnswer:
        ...


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS}


class ExtractiveAnswerBackend:
    """Compose answers from the most query-relevant retrieved sentences."""

    def __init__(self, max_sentences: int = 4, min_score: float = 0.05):
        self.max_sentences = max_sentences
        self.min_score = min_score

    def generate(self, question: str, passages: list[SearchResult]) -> GeneratedAnswer:
        usable = [p for p in passages if p.score >= self.min_score]
        if not usable:
            return GeneratedAnswer(text=ABSTENTION, citations=[], abstained=True)

        query_tokens = _content_tokens(question)
        # A single shared word (e.g. "capital") is not evidence of relevance
        # for a multi-term question; require at least two overlapping terms.
        min_overlap = 2 if len(query_tokens) >= 3 else 1
        scored: list[tuple[float, str, str]] = []
        seen: set[str] = set()
        for passage in usable:
            for sentence in split_sentences(passage.chunk.text):
                normalized = sentence.lower()
                if normalized in seen or len(sentence) < 25:
                    continue
                seen.add(normalized)
                overlap = len(query_tokens & _content_tokens(sentence))
                if overlap < min_overlap:
                    continue
                # Retrieval score breaks ties toward better-ranked passages.
                scored.append((overlap + passage.score, sentence, passage.chunk.doc_id))

        if not scored:
            return GeneratedAnswer(text=ABSTENTION, citations=[], abstained=True)

        scored.sort(key=lambda item: item[0], reverse=True)
        selected = scored[: self.max_sentences]
        parts = [f"{sentence} [{doc_id}]" for _, sentence, doc_id in selected]
        citations = list(dict.fromkeys(doc_id for _, _, doc_id in selected))
        return GeneratedAnswer(text=" ".join(parts), citations=citations)

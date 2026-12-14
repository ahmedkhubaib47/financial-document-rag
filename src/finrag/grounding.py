"""Groundedness (hallucination) checking for generated answers.

Every sentence in an answer that carries a citation is checked against the
cited document's retrieved text. A sentence is *supported* when it appears
verbatim (after normalisation) or shares at least ``min_overlap`` of its
content tokens with the cited source. Unsupported sentences are reported so
callers can suppress, flag, or escalate the answer instead of serving it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .chunking import split_sentences
from .generation import _content_tokens
from .index import SearchResult

_CITATION = re.compile(r"\[([a-z0-9][a-z0-9\-]*)\]")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _normalize(text: str) -> str:
    return _NON_ALNUM.sub(" ", text.lower()).strip()


@dataclass(frozen=True)
class GroundingReport:
    cited_sentences: int
    supported_sentences: int
    unsupported: list[str]

    @property
    def groundedness(self) -> float:
        """Fraction of cited sentences supported by their cited source."""
        if self.cited_sentences == 0:
            return 1.0
        return self.supported_sentences / self.cited_sentences


def verify_grounding(
    answer_text: str,
    passages: list[SearchResult],
    min_overlap: float = 0.6,
) -> GroundingReport:
    """Verify each cited sentence in ``answer_text`` against its source."""
    source_text: dict[str, str] = {}
    for passage in passages:
        source_text.setdefault(passage.chunk.doc_id, "")
        source_text[passage.chunk.doc_id] += " " + passage.chunk.text
    normalized_sources = {doc: _normalize(text) for doc, text in source_text.items()}
    source_tokens = {doc: _content_tokens(text) for doc, text in source_text.items()}

    cited = 0
    supported = 0
    unsupported: list[str] = []
    # Answers place citations after the sentence-final period, so split on
    # citation boundaries first and fall back to sentence splitting.
    segments = [s.strip() for s in re.split(r"(?<=\])\s+", answer_text) if s.strip()]
    if len(segments) <= 1:
        segments = split_sentences(answer_text)
    for sentence in segments:
        citations = _CITATION.findall(sentence)
        if not citations:
            continue
        cited += 1
        claim = _CITATION.sub("", sentence).strip()
        claim_tokens = _content_tokens(claim)
        ok = False
        for doc_id in citations:
            if doc_id not in normalized_sources:
                continue
            if _normalize(claim) in normalized_sources[doc_id]:
                ok = True
                break
            if claim_tokens:
                overlap = len(claim_tokens & source_tokens[doc_id]) / len(claim_tokens)
                if overlap >= min_overlap:
                    ok = True
                    break
        if ok:
            supported += 1
        else:
            unsupported.append(sentence)
    return GroundingReport(
        cited_sentences=cited,
        supported_sentences=supported,
        unsupported=unsupported,
    )

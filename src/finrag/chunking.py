"""Sentence-aware text chunking with overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .documents import Document

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“'(])")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Chunk:
    """A retrievable passage from a document."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    position: int


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping headings as their own units."""
    # Drop Markdown heading lines; they are structure, not answerable claims.
    text = re.sub(r"(?m)^#{1,6}\s+.*$", "", text)
    sentences: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = _WHITESPACE.sub(" ", block).strip()
        if not block:
            continue
        sentences.extend(part.strip() for part in _SENTENCE_BOUNDARY.split(block) if part.strip())
    return sentences


def chunk_document(
    document: Document,
    max_chars: int = 900,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Pack sentences into chunks of at most ``max_chars`` characters.

    Adjacent chunks share ``overlap_sentences`` sentences so that a fact
    spanning a chunk boundary remains retrievable from either side.
    """
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be non-negative")

    sentences = split_sentences(document.text)
    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        if current:
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}::{len(chunks)}",
                    doc_id=document.doc_id,
                    title=document.title,
                    text=" ".join(current),
                    position=len(chunks),
                )
            )

    for sentence in sentences:
        # Very long sentences (e.g. dense risk-factor prose) are hard-split.
        pieces = [sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars)]
        for piece in pieces:
            if current and current_len + 1 + len(piece) > max_chars:
                flush()
                carry = current[-overlap_sentences:] if overlap_sentences else []
                current = list(carry)
                current_len = sum(len(s) + 1 for s in current)
            current.append(piece)
            current_len += len(piece) + 1
    flush()
    return chunks


def chunk_corpus(
    documents: list[Document],
    max_chars: int = 900,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Chunk every document in a corpus, preserving document order."""
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, max_chars, overlap_sentences))
    return chunks

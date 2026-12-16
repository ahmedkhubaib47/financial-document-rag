"""Text chunking strategies for retrieval.

Three strategies are implemented so they can be compared empirically
(see ``scripts/run_evaluation.py``):

``fixed``
    Fixed-size character windows with a character overlap. Simple and
    predictable, but windows can split sentences mid-thought.
``sentence``
    Sentences packed greedily into chunks of at most ``max_chars``
    characters, with the last ``overlap_sentences`` sentences repeated at
    the start of the next chunk. Chunk boundaries always fall between
    sentences, but a chunk may span a section boundary.
``section``
    Sentence packing performed independently inside each document section
    (Markdown ``##`` headings, or ``ITEM n`` headings in plain-text
    filings). Chunks never cross a section boundary and are prefixed with
    the section heading, so heading terms (e.g. "Risk Factors") are
    themselves retrievable.

Every chunk records the section it came from (``Chunk.section``; the
section contributing most of its characters for ``fixed``/``sentence``
strategies), which enables section-level retrieval evaluation uniformly
across strategies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .documents import Document

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“'(])")
_WHITESPACE = re.compile(r"\s+")
_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_ITEM_HEADING = re.compile(r"^(ITEM\s+\d+[A-Z]?\.?\s+.*)$", re.IGNORECASE)

STRATEGIES = ("fixed", "sentence", "section")


@dataclass(frozen=True)
class Chunk:
    """A retrievable passage from a document."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    position: int
    section: str = ""


@dataclass(frozen=True)
class Section:
    """A headed region of a document (``heading`` is "" for the preamble)."""

    heading: str
    text: str


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, dropping Markdown heading lines."""
    text = re.sub(r"(?m)^#{1,6}\s+.*$", "", text)
    sentences: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = _WHITESPACE.sub(" ", block).strip()
        if not block:
            continue
        sentences.extend(part.strip() for part in _SENTENCE_BOUNDARY.split(block) if part.strip())
    return sentences


def parse_sections(text: str) -> list[Section]:
    """Split a document into headed sections.

    A level-1 Markdown heading is treated as the document title (its body
    is the preamble, heading ``""``); level-2+ headings and plain-text
    ``ITEM n ...`` lines start named sections.
    """
    sections: list[Section] = []
    heading = ""
    lines: list[str] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body or heading:
            sections.append(Section(heading=heading, text=body))

    for line in text.splitlines():
        stripped = line.strip()
        match = _MARKDOWN_HEADING.match(stripped)
        item_match = _ITEM_HEADING.match(stripped) if not match else None
        if match and len(match.group(1)) >= 2:
            flush()
            heading = match.group(2).strip()
            lines = []
        elif match:  # level-1 title: structure only
            continue
        elif item_match and len(stripped) <= 120:
            flush()
            heading = _WHITESPACE.sub(" ", item_match.group(1)).strip()
            lines = []
        else:
            lines.append(line)
    flush()
    return [s for s in sections if s.text]


def _pack_sentences(
    tagged_sentences: list[tuple[str, str]],
    max_chars: int,
    overlap_sentences: int,
) -> list[tuple[str, str]]:
    """Greedily pack (sentence, section) pairs into (text, section) chunks."""
    chunks: list[tuple[str, str]] = []
    current: list[tuple[str, str]] = []
    current_len = 0

    def flush() -> None:
        if current:
            # Attribute the chunk to the section contributing most of its
            # characters (chunks may span a boundary under this strategy).
            by_section: dict[str, int] = {}
            for sentence, section in current:
                by_section[section] = by_section.get(section, 0) + len(sentence)
            majority = max(by_section, key=by_section.get)
            chunks.append((" ".join(s for s, _ in current), majority))

    for sentence, section in tagged_sentences:
        # Very long sentences (e.g. dense risk-factor prose) are hard-split.
        pieces = [sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars)]
        for piece in pieces:
            if current and current_len + 1 + len(piece) > max_chars:
                flush()
                carry = current[-overlap_sentences:] if overlap_sentences else []
                current = list(carry)
                current_len = sum(len(s) + 1 for s, _ in current)
            current.append((piece, section))
            current_len += len(piece) + 1
    flush()
    return chunks


def _chunk_fixed(document: Document, max_chars: int, overlap_chars: int) -> list[tuple[str, str]]:
    sections = parse_sections(document.text)
    bodies: list[str] = []
    spans: list[tuple[int, int, str]] = []
    offset = 0
    for section in sections:
        body = _WHITESPACE.sub(" ", section.text).strip()
        if not body:
            continue
        spans.append((offset, offset + len(body), section.heading))
        bodies.append(body)
        offset += len(body) + 2
    full = "\n\n".join(bodies)
    if not full:
        return []

    def section_at(start: int, end: int) -> str:
        """Section contributing the most characters to window [start, end)."""
        best_heading, best_overlap = "", -1
        for span_start, span_end, heading in spans:
            overlap = max(0, min(end, span_end) - max(start, span_start))
            if overlap > best_overlap:
                best_heading, best_overlap = heading, overlap
        return best_heading

    chunks: list[tuple[str, str]] = []
    start = 0
    while start < len(full):
        end = min(start + max_chars, len(full))
        if end < len(full):
            boundary = full.rfind(" ", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        text = full[start:end].strip()
        if text:
            chunks.append((text, section_at(start, end)))
        if end >= len(full):
            break
        nxt = max(start + 1, end - overlap_chars)
        space = full.find(" ", nxt, end)
        start = space + 1 if space != -1 else nxt
    return chunks


def chunk_document(
    document: Document,
    max_chars: int = 900,
    overlap_sentences: int = 1,
    strategy: str = "sentence",
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Chunk one document with the chosen strategy.

    ``max_chars`` bounds chunk length for every strategy (the section
    strategy's heading prefix counts toward the bound).
    ``overlap_sentences`` applies to the sentence/section strategies;
    ``overlap_chars`` to fixed.
    """
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be non-negative")
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy {strategy!r}; expected one of {STRATEGIES}")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be in [0, max_chars)")

    if strategy == "fixed":
        pieces = _chunk_fixed(document, max_chars, overlap_chars)
    elif strategy == "sentence":
        tagged = [
            (sentence, section.heading)
            for section in parse_sections(document.text)
            for sentence in split_sentences(section.text)
        ]
        pieces = _pack_sentences(tagged, max_chars, overlap_sentences)
    else:  # section
        pieces = []
        for section in parse_sections(document.text):
            prefix = f"{section.heading}. " if section.heading else ""
            budget = max(100, max_chars - len(prefix))
            tagged = [(s, section.heading) for s in split_sentences(section.text)]
            for text, heading in _pack_sentences(tagged, budget, overlap_sentences):
                pieces.append((prefix + text, heading))

    return [
        Chunk(
            chunk_id=f"{document.doc_id}::{position}",
            doc_id=document.doc_id,
            title=document.title,
            text=text,
            position=position,
            section=section,
        )
        for position, (text, section) in enumerate(pieces)
    ]


def chunk_corpus(
    documents: list[Document],
    max_chars: int = 900,
    overlap_sentences: int = 1,
    strategy: str = "sentence",
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Chunk every document in a corpus, preserving document order."""
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_document(document, max_chars, overlap_sentences, strategy, overlap_chars)
        )
    return chunks

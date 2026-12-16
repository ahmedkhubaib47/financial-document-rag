"""End-to-end RAG pipeline: ingest -> redact -> chunk -> index -> answer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_corpus
from .documents import Document, load_corpus
from .generation import AnswerBackend, ExtractiveAnswerBackend
from .grounding import GroundingReport, verify_grounding
from .index import SearchResult
from .retrievers import make_retriever
from .redaction import redact_sensitive


@dataclass(frozen=True)
class QueryResponse:
    question: str
    answer: str
    citations: list[str]
    abstained: bool
    grounding: GroundingReport
    passages: list[SearchResult] = field(default_factory=list)


class RAGPipeline:
    """Retrieval-augmented question answering over a document corpus."""

    def __init__(
        self,
        backend: AnswerBackend | None = None,
        max_chars: int = 900,
        overlap_sentences: int = 1,
        retriever: str = "tfidf",
        chunking: str = "sentence",
    ):
        self.backend = backend or ExtractiveAnswerBackend()
        self.max_chars = max_chars
        self.overlap_sentences = overlap_sentences
        self.retriever_name = retriever
        self.chunking_strategy = chunking
        self.index = make_retriever(retriever)
        self.documents: list[Document] = []
        self.redaction_counts: dict[str, int] = {}

    def ingest(self, documents: list[Document]) -> dict[str, int]:
        """Redact, chunk, and index ``documents``; returns corpus statistics."""
        redacted_documents: list[Document] = []
        totals: dict[str, int] = {}
        for document in documents:
            result = redact_sensitive(document.text)
            for label, count in result.counts.items():
                totals[label] = totals.get(label, 0) + count
            redacted_documents.append(
                Document(
                    doc_id=document.doc_id,
                    title=document.title,
                    source=document.source,
                    text=result.text,
                    metadata=document.metadata,
                )
            )
        chunks = chunk_corpus(
            redacted_documents,
            self.max_chars,
            self.overlap_sentences,
            strategy=self.chunking_strategy,
        )
        self.index.fit(chunks)
        self.documents = redacted_documents
        self.redaction_counts = totals
        return {"documents": len(redacted_documents), "chunks": len(chunks)}

    def ingest_directory(self, directory: str | Path) -> dict[str, int]:
        return self.ingest(load_corpus(directory))

    def query(self, question: str, top_k: int = 5) -> QueryResponse:
        """Answer ``question`` with citations and a groundedness report."""
        passages = self.index.search(question, top_k=top_k)
        generated = self.backend.generate(question, passages)
        # Defence in depth: redact the composed answer as well.
        answer = redact_sensitive(generated.text).text
        grounding = verify_grounding(answer, passages)
        return QueryResponse(
            question=question,
            answer=answer,
            citations=generated.citations,
            abstained=generated.abstained,
            grounding=grounding,
            passages=passages,
        )

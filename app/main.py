"""FastAPI backend for the financial document RAG demonstration.

Run locally:
    uvicorn app.main:app --reload

Endpoints:
    GET  /health   service and index status
    POST /ingest   replace the index with submitted documents
    POST /query    grounded answer with citations and passage scores
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.documents import documents_from_payloads  # noqa: E402
from finrag.pipeline import RAGPipeline  # noqa: E402

app = FastAPI(
    title="Financial Document RAG",
    description="Grounded question answering over financial documents.",
    version="0.2.0",
)

pipeline = RAGPipeline(
    retriever=os.environ.get("FINRAG_RETRIEVER", "tfidf"),
    chunking=os.environ.get("FINRAG_CHUNKING", "sentence"),
)
_SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"
if os.environ.get("FINRAG_LOAD_SAMPLE", "1") == "1" and _SAMPLE_DIR.is_dir():
    pipeline.ingest_directory(_SAMPLE_DIR)


class DocumentIn(BaseModel):
    title: str
    text: str
    source: str = "api"


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "documents_indexed": len(pipeline.documents),
        "chunks_indexed": pipeline.index.size,
        "retriever": pipeline.retriever_name,
        "chunking": pipeline.chunking_strategy,
    }


@app.post("/ingest")
def ingest(request: IngestRequest) -> dict:
    documents = documents_from_payloads([d.model_dump() for d in request.documents])
    stats = pipeline.ingest(documents)
    return {**stats, "redactions": pipeline.redaction_counts}


@app.post("/query")
def query(request: QueryRequest) -> dict:
    if pipeline.index.size == 0:
        raise HTTPException(status_code=409, detail="No documents indexed; POST /ingest first")
    response = pipeline.query(request.question, top_k=request.top_k)
    return {
        "question": response.question,
        "answer": response.answer,
        "citations": response.citations,
        "abstained": response.abstained,
        "groundedness": response.grounding.groundedness,
        "unsupported_sentences": response.grounding.unsupported,
        "passages": [
            {
                "chunk_id": passage.chunk.chunk_id,
                "doc_id": passage.chunk.doc_id,
                "title": passage.chunk.title,
                "score": round(passage.score, 4),
                "text": passage.chunk.text,
            }
            for passage in response.passages
        ],
    }

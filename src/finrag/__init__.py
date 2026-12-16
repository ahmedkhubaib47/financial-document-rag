"""Financial document retrieval-augmented generation demonstration."""

from .documents import Document, load_corpus, load_document
from .pipeline import QueryResponse, RAGPipeline
from .retrievers import BM25Index, HybridIndex, make_retriever

__all__ = [
    "BM25Index",
    "Document",
    "HybridIndex",
    "QueryResponse",
    "RAGPipeline",
    "load_corpus",
    "load_document",
    "make_retriever",
]
__version__ = "0.2.0"

"""Financial document retrieval-augmented generation demonstration."""

from .documents import Document, load_corpus, load_document
from .pipeline import QueryResponse, RAGPipeline

__all__ = ["Document", "QueryResponse", "RAGPipeline", "load_corpus", "load_document"]
__version__ = "0.1.0"

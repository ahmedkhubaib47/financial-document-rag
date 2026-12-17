"""Core data structures and document loading for the financial document RAG demonstration."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Document:
    """A single source document prior to chunking."""

    doc_id: str
    title: str
    source: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "document"


def make_document(title: str, text: str, source: str = "inline") -> Document:
    """Create a document with a stable, content-derived identifier."""
    digest = hashlib.sha1(f"{title}\n{text}".encode("utf-8")).hexdigest()[:8]
    return Document(
        doc_id=f"{_slugify(title)}-{digest}",
        title=title,
        source=source,
        text=text.strip(),
    )


def load_document(path: str | Path) -> Document:
    """Load a text, Markdown, or (with the optional ``pypdf`` extra) PDF file.

    The document identifier is derived from the file stem so that citations
    remain human-readable, e.g. ``meridian-bancorp-10k-excerpt``.
    """
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        text = file_path.read_text(encoding="utf-8")
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "PDF ingestion requires the optional 'pypdf' package: "
                "pip install pypdf"
            ) from exc
        reader = PdfReader(str(file_path))
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        raise ValueError(f"Unsupported document type: {suffix or '(none)'}")

    title = file_path.stem.replace("-", " ").replace("_", " ").title()
    return Document(
        doc_id=_slugify(file_path.stem),
        title=title,
        source=str(file_path),
        text=text.strip(),
        metadata={"format": suffix.lstrip(".")},
    )


def load_corpus(directory: str | Path) -> list[Document]:
    """Load every supported document in *directory*, sorted by file name."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {root}")
    documents = [
        load_document(path)
        for path in sorted(root.iterdir())
        if path.is_file() and path.suffix.lower() in {".txt", ".md", ".markdown", ".pdf"}
    ]
    if not documents:
        raise ValueError(f"No supported documents found in {root}")
    return documents


def documents_from_payloads(payloads: Iterable[dict[str, str]]) -> list[Document]:
    """Build documents from API payloads of the form {title, text, source?}."""
    return [
        make_document(
            title=payload["title"],
            text=payload["text"],
            source=payload.get("source", "api"),
        )
        for payload in payloads
    ]

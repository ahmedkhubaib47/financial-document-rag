from finrag.chunking import chunk_document, split_sentences
from finrag.documents import Document


def _doc(text: str) -> Document:
    return Document(doc_id="test-doc", title="Test Doc", source="test", text=text)


def test_split_sentences_keeps_decimals_together():
    text = "The CET1 ratio was 11.8 percent at year-end. It rose from 11.2 percent."
    sentences = split_sentences(text)
    assert len(sentences) == 2
    assert "11.8 percent" in sentences[0]


def test_chunks_respect_max_chars_and_overlap():
    text = " ".join(
        f"Sentence number {i} discusses liquidity risk management in detail."
        for i in range(30)
    )
    chunks = chunk_document(_doc(text), max_chars=300, overlap_sentences=1)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 300 for chunk in chunks)
    # Adjacent chunks share the overlap sentence.
    first_sentences = set(split_sentences(chunks[0].text))
    second_sentences = set(split_sentences(chunks[1].text))
    assert first_sentences & second_sentences
    assert [c.chunk_id for c in chunks] == [f"test-doc::{i}" for i in range(len(chunks))]


def test_chunking_rejects_invalid_parameters():
    import pytest

    with pytest.raises(ValueError):
        chunk_document(_doc("Some text here."), max_chars=50)

import pytest

from finrag.chunking import chunk_document, parse_sections
from finrag.documents import Document

TEXT = """# Annual Report (Synthetic)

Introductory paragraph about the fictional bank and its business.

## Capital position

The CET1 ratio was 11.8 percent at year-end. Management targets a ratio
between 11 and 12 percent through the cycle. Risk-weighted assets grew.

## Liquidity

High-quality liquid assets totaled 9.7 billion dollars. The liquidity
coverage ratio averaged 124 percent in the fourth quarter.
"""


def _doc():
    return Document(doc_id="doc", title="Doc", source="test", text=TEXT)


def test_parse_sections_uses_level2_headings():
    sections = parse_sections(TEXT)
    assert [s.heading for s in sections] == ["", "Capital position", "Liquidity"]


def test_fixed_chunking_windows_and_overlap():
    long_text = "# T\n\n## S\n\n" + " ".join(
        f"Sentence {i} discusses liquidity and capital in some detail." for i in range(40)
    )
    doc = Document(doc_id="d", title="D", source="t", text=long_text)
    chunks = chunk_document(doc, max_chars=300, strategy="fixed", overlap_chars=100)
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.section == "S" for c in chunks)
    # Overlapping windows share text.
    assert chunks[0].text[-50:].split()[-1] in chunks[1].text


def test_sentence_chunking_records_sections():
    chunks = chunk_document(_doc(), max_chars=200, strategy="sentence")
    assert {c.section for c in chunks} <= {"", "Capital position", "Liquidity"}
    assert any(c.section == "Liquidity" for c in chunks)


def test_section_chunking_never_crosses_sections_and_prefixes_heading():
    chunks = chunk_document(_doc(), max_chars=900, strategy="section")
    by_section = {c.section: c for c in chunks if c.section}
    assert set(by_section) == {"Capital position", "Liquidity"}
    assert by_section["Capital position"].text.startswith("Capital position. ")
    assert "liquidity coverage" not in by_section["Capital position"].text.lower()
    assert "CET1" not in by_section["Liquidity"].text


def test_chunking_rejects_unknown_strategy_and_bad_overlap():
    with pytest.raises(ValueError):
        chunk_document(_doc(), strategy="paragraph")
    with pytest.raises(ValueError):
        chunk_document(_doc(), strategy="fixed", max_chars=200, overlap_chars=200)

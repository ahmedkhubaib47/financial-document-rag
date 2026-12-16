from finrag.redaction import redact_sensitive


def test_redacts_common_identifiers():
    text = (
        "Customer SSN 123-45-6789, email jane.doe@example.com, "
        "account number 88231-004417, card 4111 1111 1111 1111, "
        "phone (404) 555-0132."
    )
    result = redact_sensitive(text)
    for secret in ["123-45-6789", "jane.doe@example.com", "88231-004417",
                   "4111 1111 1111 1111", "555-0132"]:
        assert secret not in result.text
    assert result.counts["ssn"] == 1
    assert result.counts["email"] == 1
    assert result.total >= 4


def test_financial_figures_are_not_redacted():
    text = "Net income was $118 million and the CET1 ratio was 11.8 percent in 2025."
    result = redact_sensitive(text)
    assert result.text == text
    assert result.total == 0


def test_sample_corpus_identifiers_never_reach_the_index(pipeline):
    indexed_text = " ".join(
        passage.chunk.text
        for passage in pipeline.index.search("synthetic example case account", top_k=10)
    )
    assert "88231-004417" not in indexed_text
    assert "jane.example@example.com" not in indexed_text
    assert pipeline.redaction_counts


def test_accession_numbers_and_years_are_not_redacted():
    # Long digit strings in public filings must survive ingestion.
    text = "Accession 0000086312-26-000065, filed 2026. Years 2025 2024 2023."
    result = redact_sensitive(text)
    assert result.text == text
    assert "payment_card" not in result.counts

"""Offline tests for EDGAR parsing (no network)."""

from finrag.edgar import build_excerpt_markdown, extract_section, html_to_text, FilingInfo

HTML = """
<html><head><title>x</title><style>.a{}</style></head><body>
<p>ITEM 1A.</p><p>RISK FACTORS</p>
<p>Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. Catastrophe losses could materially affect results of operations. </p>
<table><tr><td>2025</td><td>1,234</td><td>(56)</td></tr></table>
<p>Reinsurance availability and cost may change after major events.</p>
<p>ITEM 1B. UNRESOLVED STAFF COMMENTS</p><p>None.</p>
<p>ITEM 7.</p><p>MANAGEMENT'S DISCUSSION AND ANALYSIS</p>
<p>Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. Net income increased as premiums written grew during the year. </p>
<p>ITEM 7A. QUANTITATIVE DISCLOSURES</p><p>Market risk discussion.</p>
</body></html>
"""

# A contents listing plus running page headers, as real filings produce.
WITH_TOC_AND_HEADERS = "\n".join(
    [
        "Item 1A.", "Risk Factors", "Item 1B.", "Unresolved Staff Comments",
        "Item 7.", "Management's Discussion and Analysis",
        "ITEM 1A. RISK FACTORS",
        "The company faces a wide range of risks that could affect results. " * 20,
        "Item 1A. Risk Factors",  # running page header, not a boundary
        "Interest rate movements could reduce investment income materially. " * 20,
        "ITEM 1B. UNRESOLVED STAFF COMMENTS", "Not applicable.",
        "ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS",
        "Premiums written increased during the year on rate increases. " * 20,
        "ITEM 7A. QUANTITATIVE DISCLOSURES", "Market risk.",
    ]
)


def test_html_to_text_strips_markup_and_styles():
    text = html_to_text(HTML)
    assert "Catastrophe losses" in text
    assert ".a{}" not in text
    assert "<p>" not in text


def test_extract_section_finds_risk_factors_and_mda():
    text = html_to_text(HTML)
    risk = extract_section(text, "1A", ("RISK FACTORS",))
    assert "Catastrophe losses" in risk
    assert "1,234" not in risk  # table number-soup filtered
    mda = extract_section(text, "7", ("MANAGEMENT", "DISCUSSION"))
    assert "Net income increased" in mda


def test_extract_section_skips_toc_and_running_headers():
    risk = extract_section(WITH_TOC_AND_HEADERS, "1A", ("RISK FACTORS",))
    assert "wide range of risks" in risk
    assert "Interest rate movements" in risk  # past the running header
    assert "Item 1A. Risk Factors" not in risk
    mda = extract_section(WITH_TOC_AND_HEADERS, "7", ("MANAGEMENT", "DISCUSSION"))
    assert "Premiums written increased" in mda


def test_extract_section_missing_returns_empty():
    assert extract_section("No items here.", "1A", ("RISK FACTORS",)) == ""


def test_build_excerpt_markdown_has_provenance_header():
    filing = FilingInfo(
        ticker="TRV", company="The Travelers Companies, Inc.", cik=86312,
        accession_number="0000086312-26-000065", filing_date="2026-02-12",
        report_date="2025-12-31", primary_document="trv-20251231.htm",
        url="https://www.sec.gov/Archives/edgar/data/86312/x/trv-20251231.htm",
    )
    markdown = build_excerpt_markdown(
        filing,
        {"Item 1A. Risk Factors": "Risk text.", "Item 7. Management's Discussion and Analysis": "MDA text."},
        max_chars=20000,
    )
    assert "0000086312-26-000065" in markdown
    assert "## Item 1A. Risk Factors" in markdown
    assert "## Item 7. Management's Discussion and Analysis" in markdown

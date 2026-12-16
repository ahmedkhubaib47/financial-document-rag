"""SEC EDGAR public-corpus downloader.

Downloads the most recent Form 10-K for a small set of companies from
SEC EDGAR and extracts two prose-heavy sections — Item 1A (Risk
Factors) and Item 7 (Management's Discussion and Analysis) — as
Markdown excerpts under ``data/edgar/``. These are public filings;
excerpts are truncated to a bounded length and a ``manifest.json``
records the accession number, filing date, source URL, character
counts and SHA-256 of every excerpt for provenance.

SEC fair-access rules are followed: a descriptive ``User-Agent``
header is sent on every request and requests are spaced out. Raw
filing HTML is cached under ``data/edgar/cache/`` (gitignored) so
re-runs do not re-download multi-megabyte filings.

Usage:
    python scripts/download_edgar.py [--companies JPM TRV AFL GS]
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
import urllib.request
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path

# SEC requires a descriptive User-Agent identifying the requester.
DEFAULT_USER_AGENT = "AhmedKhubaibPortfolio research contact@example.com"
_REQUEST_DELAY_SECONDS = 0.15  # stay well under SEC's 10 requests/second cap

# Ticker -> (CIK, display name). CIKs are stable SEC identifiers.
COMPANIES: dict[str, tuple[int, str]] = {
    "JPM": (19617, "JPMorgan Chase & Co."),
    "GS": (886982, "The Goldman Sachs Group, Inc."),
    "TRV": (86312, "The Travelers Companies, Inc."),
    "AFL": (4977, "Aflac Incorporated"),
    "BAC": (70858, "Bank of America Corporation"),
    "MET": (1099219, "MetLife, Inc."),
    "PGR": (80661, "The Progressive Corporation"),
    "ALL": (899051, "The Allstate Corporation"),
}

SECTIONS = (
    ("1A", "Item 1A. Risk Factors", ("RISK FACTORS",)),
    ("7", "Item 7. Management's Discussion and Analysis", ("MANAGEMENT", "DISCUSSION")),
)


@dataclass(frozen=True)
class FilingInfo:
    ticker: str
    company: str
    cik: int
    accession_number: str
    filing_date: str
    report_date: str
    primary_document: str
    url: str


def _fetch(url: str, user_agent: str = DEFAULT_USER_AGENT) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": user_agent, "Accept-Encoding": "gzip"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
        if response.headers.get("Content-Encoding") == "gzip":
            data = gzip.decompress(data)
    time.sleep(_REQUEST_DELAY_SECONDS)
    return data


def latest_10k(ticker: str, user_agent: str = DEFAULT_USER_AGENT) -> FilingInfo:
    """Look up the most recent Form 10-K for ``ticker`` via the submissions API."""
    if ticker not in COMPANIES:
        raise ValueError(f"Unknown ticker {ticker!r}; known: {sorted(COMPANIES)}")
    cik, company = COMPANIES[ticker]
    payload = json.loads(
        _fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", user_agent)
    )
    recent = payload["filings"]["recent"]
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            accession = recent["accessionNumber"][i]
            primary = recent["primaryDocument"][i]
            url = (
                f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                f"{accession.replace('-', '')}/{primary}"
            )
            return FilingInfo(
                ticker=ticker,
                company=company,
                cik=cik,
                accession_number=accession,
                filing_date=recent["filingDate"][i],
                report_date=recent["reportDate"][i],
                primary_document=primary,
                url=url,
            )
    raise LookupError(f"No Form 10-K found in recent filings for {ticker}")


class _TextExtractor(HTMLParser):
    """Minimal HTML-to-text: block elements become line breaks."""

    _BLOCK = {"p", "div", "tr", "li", "h1", "h2", "h3", "h4", "table", "br"}
    _SKIP = {"script", "style", "head"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    """Convert filing HTML to plain text, one block element per line."""
    parser = _TextExtractor()
    parser.feed(html)
    lines = []
    for line in "".join(parser.parts).splitlines():
        line = re.sub(r"[ \t\xa0]+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def _is_prose_line(line: str) -> bool:
    """Keep narrative lines; drop table number-soup and page furniture."""
    if len(line) < 3:
        return False
    alpha = sum(c.isalpha() for c in line)
    if alpha < 3:
        return False
    # Financial tables extract as digit/punctuation-heavy lines.
    if alpha / len(line) < 0.45:
        return False
    if re.fullmatch(r"[\d\s\.,\-\(\)%$]+", line):
        return False
    return True


_ITEM_RE = re.compile(r"^ITEM\s+(\d+[A-Z]?)\b\.?\s*(.*)$", re.IGNORECASE)


def extract_section(
    text: str,
    item: str,
    title_keywords: tuple[str, ...],
    max_chars: int = 20000,
) -> str:
    """Extract one Item section's prose from filing plain text.

    The table of contents also lists every Item, so all heading
    candidates are scored by the length of prose that follows them
    before the next Item heading; the real section is by far the
    longest. The excerpt is truncated to ``max_chars`` at a sentence
    boundary. Returns "" when no plausible section is found.
    """
    lines = text.splitlines()
    headings: list[tuple[int, str, str]] = []  # (line index, item, rest of line)
    for i, line in enumerate(lines):
        match = _ITEM_RE.match(line.strip())
        if match and len(line.strip()) <= 160:
            headings.append((i, match.group(1).upper(), match.group(2).upper()))

    best: tuple[int, list[str]] | None = None
    for pos, (line_idx, found_item, rest) in enumerate(headings):
        if found_item != item.upper():
            continue
        # The heading line itself or the next two lines should carry the
        # section title (filings often split "ITEM 1A." / "RISK FACTORS").
        context = rest + " " + " ".join(lines[line_idx + 1 : line_idx + 3]).upper()
        if not all(keyword in context for keyword in title_keywords):
            continue
        # The section ends at the next heading for a *different* Item;
        # repeated same-Item lines are running page headers, not boundaries.
        end = len(lines)
        for next_idx, next_item, _rest in headings[pos + 1 :]:
            if next_item != found_item:
                end = next_idx
                break
        # Skip the heading/title lines themselves.
        start = line_idx + 1
        while start < end and (
            not _is_prose_line(lines[start]) or len(lines[start]) < 40
        ) and start - line_idx <= 3:
            start += 1
        prose = [
            ln
            for ln in lines[start:end]
            if _is_prose_line(ln) and not _ITEM_RE.match(ln.strip())
        ]
        total = sum(len(ln) for ln in prose)
        if best is None or total > best[0]:
            best = (total, prose)

    if best is None or best[0] < 1000:
        return ""
    excerpt = "\n\n".join(best[1])
    if len(excerpt) > max_chars:
        cut = excerpt.rfind(". ", 0, max_chars)
        excerpt = excerpt[: cut + 1] if cut > max_chars // 2 else excerpt[:max_chars]
    return excerpt.strip()


def build_excerpt_markdown(filing: FilingInfo, sections: dict[str, str], max_chars: int) -> str:
    """Assemble the committed Markdown excerpt with a provenance header."""
    fiscal_year = filing.report_date[:4]
    header = [
        f"# {filing.company} ({filing.ticker}) — Form 10-K Excerpt, Fiscal {fiscal_year}",
        "",
        f"Public SEC EDGAR filing excerpt. Accession {filing.accession_number}, "
        f"filed {filing.filing_date}, period ended {filing.report_date}. "
        f"Source: {filing.url} "
        f"Each section below is truncated to its first {max_chars} characters of prose; "
        "tables and numeric schedules are omitted by the extractor.",
        "",
    ]
    body: list[str] = []
    for _item, title, _keywords in SECTIONS:
        if sections.get(title):
            body += [f"## {title}", "", sections[title], ""]
    return "\n".join(header + body).strip() + "\n"


def download_corpus(
    tickers: list[str],
    out_dir: str | Path,
    max_chars: int = 20000,
    user_agent: str = DEFAULT_USER_AGENT,
) -> list[dict]:
    """Download excerpts for ``tickers`` into ``out_dir``; return manifest rows."""
    out = Path(out_dir)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for ticker in tickers:
        filing = latest_10k(ticker, user_agent)
        cache_path = cache / f"{ticker.lower()}-{filing.accession_number}.htm"
        if cache_path.exists():
            html = cache_path.read_text(encoding="utf-8", errors="replace")
        else:
            html = _fetch(filing.url, user_agent).decode("utf-8", errors="replace")
            cache_path.write_text(html, encoding="utf-8")
        text = html_to_text(html)
        sections = {
            title: extract_section(text, item, keywords, max_chars)
            for item, title, keywords in SECTIONS
        }
        missing = [title for title, body in sections.items() if not body]
        if missing:
            raise LookupError(f"{ticker}: could not extract sections {missing}")
        markdown = build_excerpt_markdown(filing, sections, max_chars)
        filename = f"{ticker.lower()}-10k-fy{filing.report_date[:4]}-excerpt.md"
        (out / filename).write_text(markdown, encoding="utf-8")
        manifest.append(
            {
                **asdict(filing),
                "file": filename,
                "excerpt_chars": len(markdown),
                "section_chars": {title: len(body) for title, body in sections.items()},
                "raw_html_bytes": len(html.encode("utf-8")),
                "sha256": hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
            }
        )
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "source": "SEC EDGAR (public filings)",
                "max_chars_per_section": max_chars,
                "filings": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest

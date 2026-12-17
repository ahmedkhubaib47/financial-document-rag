"""Sensitive-information detection and redaction.

Financial documents routinely contain identifiers that must never be echoed
back by a question-answering system. Redaction runs at ingestion time (so
identifiers never enter the index) and again on generated answers as a
defense-in-depth measure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "ssn",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED-SSN]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED-EMAIL]",
    ),
    (
        "account_number",
        re.compile(
            r"(?i)\b(account|acct|routing)(?:\s*(?:no\.?|number|#))?\s*[:#]?\s*"
            r"(\d[\d-]{5,}\d)\b"
        ),
        r"\1 [REDACTED-ACCOUNT]",
    ),
    (
        "phone",
        re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
        "[REDACTED-PHONE]",
    ),
]


@dataclass(frozen=True)
class RedactionResult:
    text: str
    counts: dict[str, int]

    @property
    def total(self) -> int:
        return sum(self.counts.values())


_CARD_CANDIDATE = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")


def _luhn_valid(digits: str) -> bool:
    total = 0
    for i, char in enumerate(reversed(digits)):
        value = int(char)
        if i % 2 == 1:
            value = value * 2 - 9 if value * 2 > 9 else value * 2
        total += value
    return total % 10 == 0


def _redact_payment_cards(text: str) -> tuple[str, int]:
    """Redact 13-19 digit sequences that pass the Luhn checksum.

    The checksum requirement avoids false positives on the long digit
    strings that legitimately appear in financial filings (SEC accession
    numbers, share counts, year sequences), which a bare digit-count
    pattern would redact.
    """
    count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal count
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            count += 1
            return "[REDACTED-CARD]"
        return match.group(0)

    return _CARD_CANDIDATE.sub(replace, text), count


def redact_sensitive(text: str) -> RedactionResult:
    """Replace common personal/financial identifiers with typed placeholders."""
    counts: dict[str, int] = {}
    redacted, card_count = _redact_payment_cards(text)
    if card_count:
        counts["payment_card"] = card_count
    for label, pattern, replacement in _PATTERNS:
        redacted, n = pattern.subn(replacement, redacted)
        if n:
            counts[label] = n
    return RedactionResult(text=redacted, counts=counts)

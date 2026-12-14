"""Sensitive-information detection and redaction.

Financial documents routinely contain identifiers that must never be echoed
back by a question-answering system. Redaction runs at ingestion time (so
identifiers never enter the index) and again on generated answers as a
defence-in-depth measure.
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
        "payment_card",
        re.compile(r"\b(?:\d[ -]?){13,19}\b"),
        "[REDACTED-CARD]",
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


def redact_sensitive(text: str) -> RedactionResult:
    """Replace common personal/financial identifiers with typed placeholders."""
    counts: dict[str, int] = {}
    redacted = text
    for label, pattern, replacement in _PATTERNS:
        redacted, n = pattern.subn(replacement, redacted)
        if n:
            counts[label] = n
    return RedactionResult(text=redacted, counts=counts)

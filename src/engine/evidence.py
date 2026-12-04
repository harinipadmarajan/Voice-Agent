"""Evidence extraction and sensitive-data masking utilities."""

from __future__ import annotations

import re
from typing import Optional

# Compiled patterns for masking sensitive personal & financial identifiers
_PAN_RE = re.compile(r"\b([A-Z]{2})[A-Z]{3}[0-9]{4}([A-Z])\b")
_CARD_RE = re.compile(r"\b(\d{4})[-\s]?\d{4}[-\s]?\d{4}[-\s]?(\d{4})\b")
_AADHAAR_RE = re.compile(r"(?i)(aadhaar|uid)(\s*(?:number|no\.?|is|:)?\s*)\b\d{4}[-\s]?\d{4}[-\s]?(\d{4})\b")
_BANK_ACCT_RE = re.compile(
    r"(?i)(account\s*(?:number|no\.?)|a/c)(\s*(?:is|:)?\s*)\b\d{5,14}(\d{4})\b"
)
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_PHONE_RE = re.compile(r"(?<!\d)(\+91[-\s]?|0)?([6-9]\d{2})\d{4}(\d{3})(?!\d)")
_OTP_PIN_VALUE_RE = re.compile(
    r"(?i)\b(otp|cvv|pin|mpin|password)\b(\s*(?:is|:|=)\s*)\b\d{3,8}\b"
)


def mask_sensitive_text(text: str) -> str:
    """Mask PAN, card numbers, Aadhaar, bank accounts, emails, phone numbers, and OTP/CVV/PIN values.

    Preserves readability of surrounding context and last few characters where appropriate
    while preventing raw sensitive identifiers from leaking into logs, dashboards, or API outputs.
    """
    if not text:
        return text

    masked = _PAN_RE.sub(r"\1*******\2", text)
    masked = _CARD_RE.sub(r"\1-XXXX-XXXX-\2", masked)
    masked = _AADHAAR_RE.sub(r"\1\2XXXX-XXXX-\3", masked)
    masked = _BANK_ACCT_RE.sub(r"\1\2XXXXXX\3", masked)
    masked = _EMAIL_RE.sub(r"\1***@\2", masked)
    masked = _PHONE_RE.sub(lambda m: f"{m.group(1) or ''}{m.group(2)}XXXX{m.group(3)}", masked)
    masked = _OTP_PIN_VALUE_RE.sub(r"\1\2[REDACTED]", masked)
    return masked


def extract_evidence_snippet(
    turn_text: str,
    match_start: Optional[int] = None,
    match_end: Optional[int] = None,
    max_length: int = 280,
    mask_pii: bool = True,
) -> str:
    """Extract the exact sentence or bounded window containing a policy match.

    Args:
        turn_text: Full utterance text of the speaker turn.
        match_start: Optional start index of regex match.
        match_end: Optional end index of regex match.
        max_length: Maximum characters returned.
        mask_pii: Whether to mask sensitive identifiers in the returned evidence.
    """
    if not turn_text:
        return ""

    text = turn_text.strip()
    if match_start is not None and match_end is not None and len(text) > max_length:
        # Try to extract the sentence containing the match
        sentences = re.split(r"(?<=[.!?])\s+", text)
        offset = 0
        for sentence in sentences:
            end_offset = offset + len(sentence)
            if offset <= match_start <= end_offset or offset <= match_end <= end_offset:
                text = sentence
                break
            offset = end_offset + 1

        if len(text) > max_length:
            half = max_length // 2
            center = max(0, min(len(text), (match_start + match_end) // 2))
            start = max(0, center - half)
            end = min(len(text), start + max_length)
            prefix = "..." if start > 0 else ""
            suffix = "..." if end < len(text) else ""
            text = f"{prefix}{text[start:end].strip()}{suffix}"

    return mask_sensitive_text(text) if mask_pii else text

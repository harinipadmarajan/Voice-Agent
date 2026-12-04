"""Core domain schemas shared across audio, data, engine, database, and API layers."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


class SpeakerRole(str, Enum):
    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"
    UNKNOWN = "UNKNOWN"


class AuditStatus(str, Enum):
    PASS = "PASS"
    FLAGGED = "FLAGGED"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    ERROR = "ERROR"


class Severity(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class PolicyCategory(str, Enum):
    PRIVACY_PROTECTION = "PRIVACY_PROTECTION"
    CUSTOMER_CONSENT = "CUSTOMER_CONSENT"
    FINANCIAL_MISREPRESENTATION = "FINANCIAL_MISREPRESENTATION"
    PROHIBITED_STATEMENTS = "PROHIBITED_STATEMENTS"
    SENSITIVE_DATA_PROTECTION = "SENSITIVE_DATA_PROTECTION"


class TranscriptTurn(BaseModel):
    """Single normalized utterance in a conversation."""

    turn_index: int = Field(ge=0)
    speaker: SpeakerRole = SpeakerRole.UNKNOWN
    raw_speaker: Optional[str] = None
    text: str
    start_time: Optional[float] = Field(default=None, ge=0.0)
    end_time: Optional[float] = Field(default=None, ge=0.0)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    def format_timestamp(self) -> str:
        """Return human-readable timestamp or turn reference."""
        if self.start_time is not None and self.end_time is not None:
            return f"{self.start_time:.2f}s - {self.end_time:.2f}s"
        if self.start_time is not None:
            return f"{self.start_time:.2f}s"
        return f"turn:{self.turn_index}"


class ConversationRecord(BaseModel):
    """Canonical representation of an ingested audio or text conversation."""

    call_id: str = Field(min_length=1, max_length=128)
    source_type: str = Field(default="manual")
    turns: list[TranscriptTurn] = Field(default_factory=list)
    raw_transcript: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    transcription_failed: bool = False
    error_message: Optional[str] = None

    @model_validator(mode="after")
    def ensure_turns_from_raw(self) -> "ConversationRecord":
        if not self.turns and self.raw_transcript and not self.transcription_failed:
            lines = [ln.strip() for ln in self.raw_transcript.splitlines() if ln.strip()]
            parsed: list[TranscriptTurn] = []
            for idx, line in enumerate(lines):
                speaker, text = parse_speaker_prefix(line)
                if text:
                    parsed.append(
                        TranscriptTurn(
                            turn_index=idx,
                            speaker=speaker,
                            raw_speaker=speaker.value,
                            text=text,
                        )
                    )
            self.turns = parsed
        return self

    def full_text(self) -> str:
        """Return concatenated speaker-labeled transcript."""
        if self.turns:
            return "\n".join(f"[{t.speaker.value}] {t.text}" for t in self.turns)
        return self.raw_transcript or ""

    def content_hash(self) -> str:
        """Deterministic SHA-256 hash of normalized transcript text for deduplication."""
        normalized = "\n".join(
            f"{t.speaker.value}:{' '.join(t.text.lower().split())}" for t in self.turns
        )
        if not normalized and self.raw_transcript:
            normalized = " ".join(self.raw_transcript.lower().split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def parse_speaker_prefix(line: str) -> tuple[SpeakerRole, str]:
    """Extract speaker role from common transcript prefixes like 'Agent: ...' or '[CUSTOMER] ...'."""
    stripped = line.strip()
    prefixes = {
        "agent:": SpeakerRole.AGENT,
        "ai agent:": SpeakerRole.AGENT,
        "ai:": SpeakerRole.AGENT,
        "bot:": SpeakerRole.AGENT,
        "assistant:": SpeakerRole.AGENT,
        "representative:": SpeakerRole.AGENT,
        "[agent]": SpeakerRole.AGENT,
        "customer:": SpeakerRole.CUSTOMER,
        "user:": SpeakerRole.CUSTOMER,
        "caller:": SpeakerRole.CUSTOMER,
        "client:": SpeakerRole.CUSTOMER,
        "[customer]": SpeakerRole.CUSTOMER,
        "unknown:": SpeakerRole.UNKNOWN,
        "[unknown]": SpeakerRole.UNKNOWN,
    }
    lowered = stripped.lower()
    for prefix, role in prefixes.items():
        if lowered.startswith(prefix):
            remainder = stripped[len(prefix):].strip(" :-")
            return role, remainder
    return SpeakerRole.UNKNOWN, stripped


class ViolationDetail(BaseModel):
    """Evidence-backed policy finding."""

    rule_id: str
    policy_name: str
    violation_category: PolicyCategory
    severity: Severity
    evidence: str
    speaker: SpeakerRole
    timestamp: str
    turn_index: int
    detection_method: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    review_required: bool = False


class AuditResult(BaseModel):
    """Structured compliance audit output for a single call."""

    call_id: str
    audit_status: AuditStatus
    violation_detected: bool
    violation_category: Optional[str] = None
    severity: Optional[Severity] = None
    evidence: Optional[str] = None
    speaker: Optional[SpeakerRole] = None
    timestamp: Optional[str] = None
    detection_method: str
    review_required: bool = False
    audit_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    violations: list[ViolationDetail] = Field(default_factory=list)
    suppressed_matches: list[dict[str, Any]] = Field(default_factory=list)
    error_message: Optional[str] = None
    processing_time_ms: float = 0.0
    content_hash: str = ""
    source_type: str = "manual"
    masked_transcript: str = ""

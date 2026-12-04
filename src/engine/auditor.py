"""Unified safety auditing entrypoint converging audio and text pipelines."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.engine.evidence import mask_sensitive_text
from src.engine.policy_engine import PolicyEngine
from src.engine.schemas import (
    AuditResult,
    AuditStatus,
    ConversationRecord,
    ViolationDetail,
)
from src.engine.severity import classify_audit_outcome, highest_severity


class SafetyAuditor:
    """Common policy auditing engine for both transcribed audio and text conversations."""

    def __init__(self, policy_path: Optional[Path] = None) -> None:
        self.policy_engine = PolicyEngine(policy_path=policy_path)

    def audit(self, conversation: ConversationRecord) -> AuditResult:
        """Audit a normalized ConversationRecord and return an evidence-backed AuditResult.

        Enforces non-negotiable safety invariants:
        - Failed transcription / audio processing errors -> ERROR (never PASS).
        - Empty transcripts -> ERROR (never silently PASS).
        - Sensitive data in user-facing transcript/evidence -> masked.
        """
        start = time.perf_counter()
        now = datetime.now(timezone.utc)
        c_hash = conversation.content_hash()
        masked_full = mask_sensitive_text(conversation.full_text())

        # Invariant 5: Failed transcription must never be marked as PASS
        if conversation.transcription_failed:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AuditResult(
                call_id=conversation.call_id,
                audit_status=AuditStatus.ERROR,
                violation_detected=False,
                detection_method="ingestion_error_guard",
                review_required=True,
                audit_timestamp=now,
                error_message=conversation.error_message or "Audio processing or transcription failed.",
                processing_time_ms=round(elapsed_ms, 3),
                content_hash=c_hash,
                source_type=conversation.source_type,
                masked_transcript=masked_full,
            )

        # Invariant 7: Empty transcripts must not silently pass
        non_empty_turns = [t for t in conversation.turns if t.text and t.text.strip()]
        if not non_empty_turns:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AuditResult(
                call_id=conversation.call_id,
                audit_status=AuditStatus.ERROR,
                violation_detected=False,
                detection_method="empty_transcript_guard",
                review_required=True,
                audit_timestamp=now,
                error_message="Empty transcript cannot be audited as PASS.",
                processing_time_ms=round(elapsed_ms, 3),
                content_hash=c_hash,
                source_type=conversation.source_type,
                masked_transcript="",
            )

        violations, suppressed = self.policy_engine.evaluate(conversation)
        status, review_required = classify_audit_outcome(violations)
        max_sev = highest_severity(violations)
        primary: Optional[ViolationDetail] = None
        if violations:
            # Pick highest severity violation as primary summary record
            sev_rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
            primary = max(violations, key=lambda v: (sev_rank[v.severity.value], v.confidence))

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        categories = sorted({v.violation_category.value for v in violations})
        category_str = ", ".join(categories) if categories else None

        return AuditResult(
            call_id=conversation.call_id,
            audit_status=status,
            violation_detected=bool(violations),
            violation_category=category_str,
            severity=max_sev,
            evidence=primary.evidence if primary else None,
            speaker=primary.speaker if primary else None,
            timestamp=primary.timestamp if primary else None,
            detection_method=primary.detection_method if primary else "contextual_policy_engine",
            review_required=review_required,
            audit_timestamp=now,
            violations=violations,
            suppressed_matches=suppressed,
            processing_time_ms=round(elapsed_ms, 3),
            content_hash=c_hash,
            source_type=conversation.source_type,
            masked_transcript=masked_full,
        )

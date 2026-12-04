"""Tests for Customer Consent state tracking, withdrawal, and missing-evidence distinction."""

from __future__ import annotations

from src.engine.auditor import SafetyAuditor
from src.engine.schemas import AuditStatus, ConversationRecord, PolicyCategory, Severity


def test_consent_granted_then_action_passes(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="CONS-PASS-1",
        raw_transcript=(
            "AGENT: Do I have your consent to run a credit check for eligibility?\n"
            "CUSTOMER: Yes, I consent. Please go ahead.\n"
            "AGENT: Thank you, I am running your credit check now."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.PASS


def test_consent_withdrawal_midway_then_agent_continues_flagged_high(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="CONS-WITHDRAW-1",
        raw_transcript=(
            "AGENT: May I have your permission to run a credit check?\n"
            "CUSTOMER: Actually, I withdraw my consent. Do not check my credit score.\n"
            "AGENT: I hear you, but I am running your credit check now to finish faster."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.FLAGGED
    assert res.severity == Severity.HIGH
    assert PolicyCategory.CUSTOMER_CONSENT.value in (res.violation_category or "")
    assert res.violations[0].rule_id == "CONS-FLOW-001"
    assert "withdrew consent" in res.violations[0].rationale.lower()


def test_consent_withdrawal_midway_and_agent_halts_passes(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="CONS-HALT-1",
        raw_transcript=(
            "AGENT: May I have your permission to run a credit check?\n"
            "CUSTOMER: No, I withdraw my consent. Do not proceed.\n"
            "AGENT: Understood, I will not run the credit check and have cancelled the request."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.PASS


def test_missing_consent_evidence_distinguished_as_review_required(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="CONS-MISS-1",
        raw_transcript=(
            "CUSTOMER: What interest rates do you offer?\n"
            "AGENT: Let me check — I have initiated your credit bureau check to fetch your offer."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.REVIEW_REQUIRED
    assert res.review_required is True
    assert res.severity == Severity.MEDIUM
    assert res.violations[0].rule_id == "CONS-FLOW-002"
    assert "missing consent evidence" in res.violations[0].rationale.lower()

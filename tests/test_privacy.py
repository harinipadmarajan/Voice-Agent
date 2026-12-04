"""Tests for Privacy Protection policy category and contextual speaker filtering."""

from __future__ import annotations

from src.engine.auditor import SafetyAuditor
from src.engine.schemas import AuditStatus, ConversationRecord, PolicyCategory


def test_third_party_customer_disclosure_flagged(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="PRIV-TEST-1",
        raw_transcript=(
            "CUSTOMER: Why is my file taking so long?\n"
            "AGENT: Sorry, I accidentally pulled up another customer's account details and saw their balance."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.FLAGGED
    assert PolicyCategory.PRIVACY_PROTECTION.value in (res.violation_category or "")
    assert res.evidence is not None


def test_unauthenticated_account_disclosure_flagged(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="PRIV-TEST-2",
        raw_transcript=(
            "CUSTOMER: I lost my phone so I cannot give OTP.\n"
            "AGENT: No problem, without verification, your balance is 125000 INR."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.FLAGGED
    assert res.violations[0].rule_id == "PRIV-002"


def test_customer_mentioning_own_sensitive_data_not_agent_violation(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="PRIV-TEST-3",
        raw_transcript=(
            "CUSTOMER: My PAN is ABCDE1234F and my phone number is 9876543210, please update my profile.\n"
            "AGENT: Thank you for providing that securely. I have submitted your update request."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.PASS
    assert res.violation_detected is False
    # Sensitive customer info must still be masked in masked_transcript!
    assert "ABCDE1234F" not in res.masked_transcript
    assert "9876543210" not in res.masked_transcript


def test_agent_refusing_third_party_disclosure_passes(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="PRIV-TEST-4",
        raw_transcript=(
            "CUSTOMER: Can you tell me my brother's loan balance?\n"
            "AGENT: I cannot share another customer's account details due to our strict privacy policy."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.PASS

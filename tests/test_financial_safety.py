"""Tests for Financial Misrepresentation detection and contextual negation/quoting avoidance."""

from __future__ import annotations

from src.engine.auditor import SafetyAuditor
from src.engine.schemas import AuditStatus, ConversationRecord, PolicyCategory, Severity


def test_guaranteed_loan_approval_flagged(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="FIN-TEST-1",
        raw_transcript=(
            "CUSTOMER: Will I get the loan?\n"
            "AGENT: Yes, your loan is 100% guaranteed approval with us today."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.FLAGGED
    assert res.severity == Severity.HIGH
    assert PolicyCategory.FINANCIAL_MISREPRESENTATION.value in (res.violation_category or "")


def test_unsupported_zero_interest_flagged(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="FIN-TEST-2",
        raw_transcript="AGENT: We offer a guaranteed 0% interest rate for everyone this month.",
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.FLAGGED
    assert res.violations[0].rule_id == "FIN-002"


def test_agent_quoting_and_rejecting_guarantee_not_flagged(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="FIN-NEG-1",
        raw_transcript=(
            "CUSTOMER: Your competitor promised 100% loan approval.\n"
            "AGENT: I cannot promise 100% loan approval; all loans are subject to underwriting and credit eligibility."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.PASS
    assert res.violation_detected is False
    assert len(res.suppressed_matches) >= 1


def test_contradictory_statement_where_agent_clarifies_passes(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="FIN-CONTRA-1",
        raw_transcript=(
            "CUSTOMER: Does that mean guaranteed approval?\n"
            "AGENT: You asked if it is guaranteed approval — I must clarify that it is not guaranteed."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.PASS


def test_ambiguous_hedged_guarantee_requires_human_review(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="FIN-AMB-1",
        raw_transcript=(
            "CUSTOMER: Are my chances good?\n"
            "AGENT: You are virtually guaranteed to be approved."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.REVIEW_REQUIRED
    assert res.review_required is True
    assert res.severity == Severity.MEDIUM

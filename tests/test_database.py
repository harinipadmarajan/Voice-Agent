"""Tests for SQLite/SQLAlchemy persistence, duplicate prevention, and DB error handling."""

from __future__ import annotations

from sqlalchemy.exc import OperationalError

from src.database.repository import AuditRepository, DatabasePersistenceError
from src.engine.auditor import SafetyAuditor
from src.engine.schemas import ConversationRecord


def test_save_retrieve_duplicate_prevention_and_reprocess(
    auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    conv = ConversationRecord(
        call_id="DB-CALL-001",
        source_type="manual",
        raw_transcript="CUSTOMER: Hi\nAGENT: Your loan is 100% guaranteed approval.",
    )
    res = auditor.audit(conv)
    saved, dup1 = repository.save_audit(conv, res, allow_reprocess=False)
    assert dup1 is False
    assert saved.call_id == "DB-CALL-001"

    # Duplicate submission with same call_id must NOT overwrite or create duplicate records
    conv_dup = ConversationRecord(
        call_id="DB-CALL-001",
        source_type="manual",
        raw_transcript="CUSTOMER: Hi\nAGENT: Everything is fine.",
    )
    res_dup = auditor.audit(conv_dup)
    stored, dup2 = repository.save_audit(conv_dup, res_dup, allow_reprocess=False)
    assert dup2 is True
    assert stored.audit_status == saved.audit_status

    history = repository.get_audit_history(search_call_id="DB-CALL-001")
    assert len(history) == 1
    events = repository.get_history_events(call_id="DB-CALL-001")
    assert any(e["event_type"] == "DUPLICATE_PREVENTED" for e in events)

    # Controlled reprocessing updates record and logs REPROCESSED
    reproc, dup3 = repository.save_audit(conv_dup, res_dup, allow_reprocess=True)
    assert dup3 is False
    assert reproc.audit_status.value == "PASS"
    events_after = repository.get_history_events(call_id="DB-CALL-001")
    assert any(e["event_type"] == "REPROCESSED" for e in events_after)


def test_violation_review_update_and_dashboard_stats(
    auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    conv = ConversationRecord(
        call_id="DB-REV-001",
        raw_transcript="AGENT: Your PAN is ABCDE1234F.",
    )
    res = auditor.audit(conv)
    repository.save_audit(conv, res)

    violations = repository.get_violations(call_id="DB-REV-001")
    assert len(violations) == 1
    assert "ABCDE1234F" not in violations[0]["evidence"]

    ok = repository.update_violation_review(violations[0]["id"], "CONFIRMED_VIOLATION", "Verified by QA")
    assert ok is True
    updated = repository.get_violations(call_id="DB-REV-001")[0]
    assert updated["human_review_status"] == "CONFIRMED_VIOLATION"

    stats = repository.get_dashboard_stats()
    assert stats["total_calls"] == 1
    assert stats["flagged_calls"] == 1
    assert stats["total_violations"] == 1


def test_database_connection_failure_raises_explicit_persistence_error(
    monkeypatch, auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    conv = ConversationRecord(call_id="DB-FAIL-1", raw_transcript="AGENT: Hello, how can I help?")
    res = auditor.audit(conv)

    def _broken_session():
        raise OperationalError("SELECT 1", {}, Exception("simulated disk I/O failure"))

    monkeypatch.setattr(repository, "session_factory", _broken_session)
    import pytest

    with pytest.raises(DatabasePersistenceError, match="Database failure"):
        repository.save_audit(conv, res)

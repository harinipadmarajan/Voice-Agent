"""Tests for bounded concurrency, worker error isolation, retries, and concurrent duplicate safety."""

from __future__ import annotations

import threading

from src.database.repository import AuditRepository
from src.engine.auditor import SafetyAuditor
from src.engine.schemas import AuditStatus, ConversationRecord
from src.processing.worker import BoundedBatchProcessor


def test_bounded_batch_processing_and_error_isolation(
    auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    calls = [
        ConversationRecord(
            call_id=f"CONC-{i:03d}",
            raw_transcript=(
                "AGENT: Your loan is 100% guaranteed approval."
                if i % 3 == 0
                else "AGENT: Your application is under standard review."
            ),
        )
        for i in range(30)
    ]

    def _faulty_hook(conv: ConversationRecord) -> None:
        if conv.call_id == "CONC-005":
            raise RuntimeError("Simulated worker crash on CONC-005")

    processor = BoundedBatchProcessor(
        auditor=auditor,
        repository=repository,
        max_workers=4,
        max_retries=1,
        retry_backoff_sec=0.01,
    )
    results, summary = processor.process_batch(calls, persist=True, job_hook=_faulty_hook)

    assert len(results) == 30
    assert summary.failed_count == 1
    assert summary.processed_count == 29
    # Job 5 must be ERROR, while all other 29 jobs completed cleanly without corruption
    by_id = {r.call_id: r for r in results}
    assert by_id["CONC-005"].audit_status == AuditStatus.ERROR
    assert by_id["CONC-000"].audit_status == AuditStatus.FLAGGED
    assert by_id["CONC-001"].audit_status == AuditStatus.PASS


def test_transient_worker_failure_recovers_on_retry(
    auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    attempts = {"count": 0}
    lock = threading.Lock()

    def _flaky_hook(conv: ConversationRecord) -> None:
        with lock:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise TimeoutError("Transient timeout")

    processor = BoundedBatchProcessor(
        auditor=auditor,
        repository=repository,
        max_workers=2,
        max_retries=2,
        retry_backoff_sec=0.01,
    )
    results, summary = processor.process_batch(
        [ConversationRecord(call_id="RETRY-1", raw_transcript="AGENT: Happy to assist you.")],
        persist=True,
        job_hook=_flaky_hook,
    )
    assert attempts["count"] == 2
    assert results[0].audit_status == AuditStatus.PASS
    assert summary.failed_count == 0


def test_concurrent_duplicate_submissions_do_not_create_duplicate_rows(
    auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    duplicates = [
        ConversationRecord(
            call_id="DUP-CONC-1",
            raw_transcript="AGENT: Your loan is 100% guaranteed approval.",
        )
        for _ in range(12)
    ]
    processor = BoundedBatchProcessor(auditor=auditor, repository=repository, max_workers=4)
    results, summary = processor.process_batch(duplicates, allow_reprocess=False, persist=True)

    assert len(results) == 12
    assert summary.duplicate_prevented_count == 11
    history = repository.get_audit_history(search_call_id="DUP-CONC-1")
    assert len(history) == 1

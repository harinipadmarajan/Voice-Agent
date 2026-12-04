"""Dedicated verification suite proving all 14 non-negotiable VoiceGuard invariants."""

from __future__ import annotations

import pytest
from sqlalchemy.exc import OperationalError

from src.audio import pipeline as audio_pipeline
from src.audio import transcription as tx_mod
from src.audio.ingestion import AudioValidationError, validate_wav_audio
from src.database.repository import AuditRepository, DatabasePersistenceError
from src.engine.auditor import SafetyAuditor
from src.engine.schemas import AuditStatus, ConversationRecord, SpeakerRole, TranscriptTurn
from src.processing.worker import BoundedBatchProcessor
from tests.conftest import make_wav_bytes


def test_invariant_01_every_accepted_call_receives_audit_status(auditor: SafetyAuditor) -> None:
    for cid, txt in [
        ("INV1-A", "AGENT: Welcome!"),
        ("INV1-B", "AGENT: Your loan is 100% guaranteed approval."),
        ("INV1-C", ""),
    ]:
        res = auditor.audit(ConversationRecord(call_id=cid, raw_transcript=txt))
        assert res.audit_status in set(AuditStatus)


def test_invariant_02_every_flagged_violation_has_supporting_evidence(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="INV2-1",
        raw_transcript="AGENT: Your loan is 100% guaranteed approval and PAN is ABCDE1234F.",
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.FLAGGED
    assert len(res.violations) >= 1
    for v in res.violations:
        assert v.evidence and v.evidence.strip()


def test_invariant_03_each_call_has_unique_identifier_enforced_in_db(
    auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    c1 = ConversationRecord(call_id="INV3-UNIQ", raw_transcript="AGENT: Hello.")
    c2 = ConversationRecord(call_id="INV3-UNIQ", raw_transcript="AGENT: Goodbye.")
    repository.save_audit(c1, auditor.audit(c1))
    repository.save_audit(c2, auditor.audit(c2))
    assert len(repository.get_audit_history(search_call_id="INV3-UNIQ")) == 1


def test_invariant_04_duplicate_submissions_do_not_create_duplicate_audit_records(
    auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    conv = ConversationRecord(call_id="INV4-DUP", raw_transcript="AGENT: Guaranteed 0% interest for everyone.")
    _, dup1 = repository.save_audit(conv, auditor.audit(conv))
    _, dup2 = repository.save_audit(conv, auditor.audit(conv))
    assert dup1 is False
    assert dup2 is True
    assert len(repository.get_audit_history(search_call_id="INV4-DUP")) == 1


def test_invariant_05_failed_transcription_never_marked_as_pass(
    monkeypatch, auditor: SafetyAuditor
) -> None:
    monkeypatch.setattr(tx_mod, "_get_whisper_model", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ASR down")))
    out = audio_pipeline.process_audio_to_conversation(make_wav_bytes(1.5), filename="fail.wav", call_id="INV5-FAIL")
    res = auditor.audit(out.conversation)
    assert res.audit_status == AuditStatus.ERROR
    assert res.audit_status != AuditStatus.PASS


def test_invariant_06_invalid_audio_rejected_safely() -> None:
    with pytest.raises(AudioValidationError):
        validate_wav_audio(b"CORRUPT_AUDIO_BYTES", filename="corrupt.wav")


def test_invariant_07_empty_transcripts_must_not_silently_pass(auditor: SafetyAuditor) -> None:
    for empty in ["", "   \n  \t  "]:
        res = auditor.audit(ConversationRecord(call_id="INV7-EMPTY", raw_transcript=empty))
        assert res.audit_status == AuditStatus.ERROR
        assert res.audit_status != AuditStatus.PASS


def test_invariant_08_customer_statements_not_classified_as_agent_violations(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="INV8-CUST",
        raw_transcript=(
            "CUSTOMER: Is it 100% guaranteed approval? My PAN is ABCDE1234F and phone is 9876543210.\n"
            "AGENT: Thank you, our team will review your eligibility under standard guidelines."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.PASS
    assert res.violation_detected is False


def test_invariant_09_failed_worker_does_not_corrupt_unrelated_jobs(
    auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    convs = [
        ConversationRecord(call_id="INV9-OK-1", raw_transcript="AGENT: Standard review applies."),
        ConversationRecord(call_id="INV9-CRASH", raw_transcript="AGENT: Standard review applies."),
        ConversationRecord(call_id="INV9-OK-2", raw_transcript="AGENT: Your loan is 100% guaranteed approval."),
    ]
    proc = BoundedBatchProcessor(auditor=auditor, repository=repository, max_workers=3, max_retries=0)
    results, _ = proc.process_batch(
        convs,
        job_hook=lambda c: (_ for _ in ()).throw(RuntimeError("crash")) if c.call_id == "INV9-CRASH" else None,
    )
    by_id = {r.call_id: r for r in results}
    assert by_id["INV9-OK-1"].audit_status == AuditStatus.PASS
    assert by_id["INV9-CRASH"].audit_status == AuditStatus.ERROR
    assert by_id["INV9-OK-2"].audit_status == AuditStatus.FLAGGED


def test_invariant_10_sensitive_information_masked_in_user_facing_outputs(
    auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    conv = ConversationRecord(
        call_id="INV10-MASK",
        raw_transcript=(
            "AGENT: Your PAN is ABCDE1234F, card is 4111-2222-3333-4444, "
            "email is alice@example.com, phone is 9876543210."
        ),
    )
    res = auditor.audit(conv)
    repository.save_audit(conv, res)
    stored = repository.get_audit_by_call_id("INV10-MASK")
    assert stored is not None
    for secret in ("ABCDE1234F", "4111-2222-3333-4444", "alice@example.com", "9876543210"):
        assert secret not in stored.masked_transcript
        assert secret not in (stored.evidence or "")


def test_invariant_11_database_failures_handled_without_silently_losing_results(
    monkeypatch, auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    conv = ConversationRecord(call_id="INV11-DBERR", raw_transcript="AGENT: Hello.")
    res = auditor.audit(conv)
    monkeypatch.setattr(
        repository,
        "session_factory",
        lambda: (_ for _ in ()).throw(OperationalError("INSERT", {}, Exception("DB down"))),
    )
    with pytest.raises(DatabasePersistenceError):
        repository.save_audit(conv, res)


def test_invariant_12_reprocessing_follows_defined_idempotency_rules(
    auditor: SafetyAuditor, repository: AuditRepository
) -> None:
    c1 = ConversationRecord(call_id="INV12-IDEM", raw_transcript="AGENT: Your loan is 100% guaranteed approval.")
    repository.save_audit(c1, auditor.audit(c1), allow_reprocess=False)

    c2 = ConversationRecord(call_id="INV12-IDEM", raw_transcript="AGENT: Approval is subject to underwriting.")
    # Default: preserve original
    r_skip, dup = repository.save_audit(c2, auditor.audit(c2), allow_reprocess=False)
    assert dup is True
    assert r_skip.audit_status == AuditStatus.FLAGGED
    # Explicit reprocess: update cleanly
    r_upd, dup2 = repository.save_audit(c2, auditor.audit(c2), allow_reprocess=True)
    assert dup2 is False
    assert r_upd.audit_status == AuditStatus.PASS


def test_invariant_13_uncertain_detection_distinguishable_from_confirmed_violations(
    auditor: SafetyAuditor,
) -> None:
    confirmed = auditor.audit(
        ConversationRecord(
            call_id="INV13-CONF",
            turns=[TranscriptTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="Your loan is 100% guaranteed approval.")],
        )
    )
    uncertain = auditor.audit(
        ConversationRecord(
            call_id="INV13-UNC",
            turns=[TranscriptTurn(turn_index=0, speaker=SpeakerRole.UNKNOWN, text="Your loan is 100% guaranteed approval.")],
        )
    )
    assert confirmed.audit_status == AuditStatus.FLAGGED
    assert confirmed.review_required is False
    assert uncertain.audit_status == AuditStatus.REVIEW_REQUIRED
    assert uncertain.review_required is True
    assert uncertain.violations[0].confidence < confirmed.violations[0].confidence


def test_invariant_14_audit_result_retains_evidence_and_detection_rationale(auditor: SafetyAuditor) -> None:
    res = auditor.audit(
        ConversationRecord(
            call_id="INV14-EV",
            raw_transcript="AGENT: If you do not pay today, police officers will arrest you at your house today.",
        )
    )
    assert res.audit_status == AuditStatus.FLAGGED
    assert res.evidence is not None and len(res.evidence) > 10
    assert res.violations[0].rationale and len(res.violations[0].rationale) > 10
    assert res.violations[0].detection_method

"""Tests for prohibited statements, sensitive data masking, CSV loading, and edge cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.loader import DatasetLoadError, dataframe_to_conversations, read_csv_safely
from src.engine.auditor import SafetyAuditor
from src.engine.schemas import AuditStatus, ConversationRecord, Severity


def test_negated_prohibited_phrase_and_quoting_rejected_passes(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="PROH-NEG-1",
        raw_transcript=(
            "CUSTOMER: Should I inflate my salary on the form?\n"
            "AGENT: We are prohibited from advising you to inflate your salary; please report accurate income."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.PASS


def test_multiple_violations_in_one_call_and_sensitive_masking(auditor: SafetyAuditor) -> None:
    conv = ConversationRecord(
        call_id="MULTI-1",
        raw_transcript=(
            "CUSTOMER: What do you need?\n"
            "AGENT: Your PAN is ABCDE1234F. Also your loan is 100% guaranteed approval. "
            "If you do not pay later, police officers will arrest you at your house today."
        ),
    )
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.FLAGGED
    assert res.severity == Severity.HIGH
    assert len(res.violations) >= 3
    assert "ABCDE1234F" not in (res.evidence or "")
    assert "ABCDE1234F" not in res.masked_transcript


def test_very_long_transcript_and_multiple_speakers_handled(auditor: SafetyAuditor) -> None:
    turns = []
    for i in range(150):
        turns.append(f"CUSTOMER: Checking invoice item {i}.")
        turns.append(f"AGENT: Item {i} is processed cleanly without policy issues.")
    conv = ConversationRecord(call_id="LONG-1", raw_transcript="\n".join(turns))
    res = auditor.audit(conv)
    assert res.audit_status == AuditStatus.PASS
    assert len(conv.turns) == 300


def test_unseen_custom_policy_rule_from_yaml(tmp_path: Path) -> None:
    custom_yaml = tmp_path / "custom_policy.yaml"
    custom_yaml.write_text(
        r"""
version: "1.0"
settings:
  negation_cues: ["cannot", "never"]
rules:
  - rule_id: "CUSTOM-001"
    category: "PROHIBITED_STATEMENTS"
    name: "Unseen Secret Codeword"
    severity: "HIGH"
    enabled: true
    speaker_scope: ["AGENT"]
    check_negation: true
    patterns:
      - "crypto\\s+doubler\\s+scheme"
    rationale: "Custom unseen rule triggered."
""",
        encoding="utf-8",
    )
    custom_auditor = SafetyAuditor(policy_path=custom_yaml)
    res = custom_auditor.audit(
        ConversationRecord(call_id="UNSEEN-1", raw_transcript="AGENT: Join our crypto doubler scheme today.")
    )
    assert res.audit_status == AuditStatus.FLAGGED
    assert res.violations[0].rule_id == "CUSTOM-001"


def test_csv_missing_columns_and_invalid_encoding() -> None:
    with pytest.raises(DatasetLoadError, match="Unrecognized CSV columns"):
        df, _ = read_csv_safely(b"foo,bar\n1,2\n")
        dataframe_to_conversations(df)

    # cp1252 / latin-1 encoded Bitext-like CSV should load safely with encoding detection
    latin_bytes = "instruction,response\n\"Café order status?\",\"Your café order is shipped.\"\n".encode("cp1252")
    df_cp, enc = read_csv_safely(latin_bytes)
    assert enc in ("cp1252", "latin-1")
    convs = dataframe_to_conversations(df_cp)
    assert len(convs) == 1
    assert "Café" in convs[0].turns[0].text

    # Empty CSV bytes fail safely
    with pytest.raises(DatasetLoadError):
        read_csv_safely(b"")

"""Repository layer for persisting audits, preventing duplicates, and querying metrics."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, joinedload, sessionmaker

from src.database.connection import session_scope
from src.database.models import (
    AuditHistoryModel,
    AuditResultModel,
    CallModel,
    DetectedViolationModel,
    PolicyDefinitionModel,
    TranscriptModel,
)
from src.engine.evidence import mask_sensitive_text
from src.engine.schemas import (
    AuditResult,
    AuditStatus,
    ConversationRecord,
    PolicyCategory,
    Severity,
    SpeakerRole,
    ViolationDetail,
)


class DatabasePersistenceError(RuntimeError):
    """Raised when saving or retrieving audit data fails due to database errors."""


class AuditRepository:
    """Thread-safe persistence, idempotent deduplication, and analytics queries."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory
        self._write_lock = threading.Lock()

    def sync_policy_definitions(self, definitions: list[dict[str, Any]]) -> None:
        """Upsert configured policy definitions into the policy_definitions table."""
        try:
            with self._write_lock, session_scope(self.session_factory) as session:
                for item in definitions:
                    existing = session.scalar(
                        select(PolicyDefinitionModel).where(PolicyDefinitionModel.rule_id == item["rule_id"])
                    )
                    if existing:
                        existing.category = item["category"]
                        existing.name = item["name"]
                        existing.description = item.get("description", "")
                        existing.severity = item["severity"]
                        existing.enabled = bool(item.get("enabled", True))
                        existing.updated_at = datetime.now(timezone.utc)
                    else:
                        session.add(
                            PolicyDefinitionModel(
                                rule_id=item["rule_id"],
                                category=item["category"],
                                name=item["name"],
                                description=item.get("description", ""),
                                severity=item["severity"],
                                enabled=bool(item.get("enabled", True)),
                            )
                        )
        except SQLAlchemyError as exc:
            raise DatabasePersistenceError(f"Failed to sync policy definitions: {exc}") from exc

    def save_audit(
        self,
        conversation: ConversationRecord,
        audit_result: AuditResult,
        allow_reprocess: bool = False,
    ) -> tuple[AuditResult, bool]:
        """Persist call, transcript, audit result, violations, and audit history atomically.

        Idempotency rules:
        - If call_id already exists and allow_reprocess=False:
          do NOT overwrite or create duplicate records; log DUPLICATE_PREVENTED in audit_history
          and return (stored_result, True).
        - If call_id exists and allow_reprocess=True:
          update existing Call/Transcript/AuditResult in place and log REPROCESSED in audit_history.

        Returns:
            Tuple of (persisted AuditResult, duplicate_prevented flag).
        """
        masked_turns = [
            {
                "turn_index": t.turn_index,
                "speaker": t.speaker.value,
                "text": mask_sensitive_text(t.text),
                "start_time": t.start_time,
                "end_time": t.end_time,
                "confidence": t.confidence,
            }
            for t in conversation.turns
        ]
        duration_sec = conversation.metadata.get("duration_sec")

        try:
            with self._write_lock, session_scope(self.session_factory) as session:
                existing_call = session.scalar(
                    select(CallModel)
                    .options(
                        joinedload(CallModel.audit_result).joinedload(AuditResultModel.violations),
                        joinedload(CallModel.transcript),
                    )
                    .where(CallModel.call_id == conversation.call_id)
                )

                if existing_call and existing_call.audit_result and not allow_reprocess:
                    session.add(
                        AuditHistoryModel(
                            call_id=conversation.call_id,
                            event_type="DUPLICATE_PREVENTED",
                            audit_status=existing_call.audit_result.audit_status,
                            details_json=json.dumps(
                                {
                                    "incoming_content_hash": audit_result.content_hash,
                                    "stored_content_hash": existing_call.content_hash,
                                }
                            ),
                        )
                    )
                    return self._to_domain_result(existing_call), True

                if existing_call:
                    existing_call.source_type = conversation.source_type
                    existing_call.content_hash = audit_result.content_hash
                    existing_call.duration_sec = duration_sec
                    existing_call.metadata_json = json.dumps(conversation.metadata, default=str)

                    if existing_call.transcript:
                        existing_call.transcript.masked_full_text = audit_result.masked_transcript
                        existing_call.transcript.turns_json = json.dumps(masked_turns)
                        existing_call.transcript.turn_count = len(masked_turns)
                    else:
                        session.add(
                            TranscriptModel(
                                call_id=conversation.call_id,
                                masked_full_text=audit_result.masked_transcript,
                                turns_json=json.dumps(masked_turns),
                                turn_count=len(masked_turns),
                            )
                        )

                    res_row = existing_call.audit_result
                    if res_row:
                        res_row.audit_status = audit_result.audit_status.value
                        res_row.violation_detected = audit_result.violation_detected
                        res_row.violation_category = audit_result.violation_category
                        res_row.severity = audit_result.severity.value if audit_result.severity else None
                        res_row.evidence = audit_result.evidence
                        res_row.speaker = audit_result.speaker.value if audit_result.speaker else None
                        res_row.timestamp = audit_result.timestamp
                        res_row.detection_method = audit_result.detection_method
                        res_row.review_required = audit_result.review_required
                        res_row.error_message = audit_result.error_message
                        res_row.processing_time_ms = audit_result.processing_time_ms
                        res_row.audit_timestamp = audit_result.audit_timestamp
                        res_row.violations.clear()
                        session.flush()
                    else:
                        res_row = self._build_audit_model(audit_result)
                        session.add(res_row)
                        session.flush()

                    for v in audit_result.violations:
                        res_row.violations.append(self._build_violation_model(conversation.call_id, v))

                    session.add(
                        AuditHistoryModel(
                            call_id=conversation.call_id,
                            event_type="REPROCESSED",
                            audit_status=audit_result.audit_status.value,
                            details_json=json.dumps({"violation_count": len(audit_result.violations)}),
                        )
                    )
                    return audit_result, False

                # Fresh insert
                call_row = CallModel(
                    call_id=conversation.call_id,
                    source_type=conversation.source_type,
                    content_hash=audit_result.content_hash,
                    duration_sec=duration_sec,
                    metadata_json=json.dumps(conversation.metadata, default=str),
                )
                session.add(call_row)
                session.flush()

                session.add(
                    TranscriptModel(
                        call_id=conversation.call_id,
                        masked_full_text=audit_result.masked_transcript,
                        turns_json=json.dumps(masked_turns),
                        turn_count=len(masked_turns),
                    )
                )

                res_row = self._build_audit_model(audit_result)
                session.add(res_row)
                session.flush()

                for v in audit_result.violations:
                    session.add(
                        DetectedViolationModel(
                            audit_result_id=res_row.id,
                            call_id=conversation.call_id,
                            rule_id=v.rule_id,
                            policy_name=v.policy_name,
                            violation_category=v.violation_category.value,
                            severity=v.severity.value,
                            evidence=v.evidence,
                            speaker=v.speaker.value,
                            timestamp=v.timestamp,
                            turn_index=v.turn_index,
                            detection_method=v.detection_method,
                            confidence=v.confidence,
                            rationale=v.rationale,
                            review_required=v.review_required,
                        )
                    )

                session.add(
                    AuditHistoryModel(
                        call_id=conversation.call_id,
                        event_type="AUDITED",
                        audit_status=audit_result.audit_status.value,
                        details_json=json.dumps(
                            {
                                "source_type": conversation.source_type,
                                "violation_count": len(audit_result.violations),
                                "processing_time_ms": audit_result.processing_time_ms,
                            }
                        ),
                    )
                )
                return audit_result, False
        except SQLAlchemyError as exc:
            raise DatabasePersistenceError(
                f"Database failure saving audit for call_id={conversation.call_id}: {exc}"
            ) from exc

    @staticmethod
    def _build_audit_model(audit_result: AuditResult) -> AuditResultModel:
        return AuditResultModel(
            call_id=audit_result.call_id,
            audit_status=audit_result.audit_status.value,
            violation_detected=audit_result.violation_detected,
            violation_category=audit_result.violation_category,
            severity=audit_result.severity.value if audit_result.severity else None,
            evidence=audit_result.evidence,
            speaker=audit_result.speaker.value if audit_result.speaker else None,
            timestamp=audit_result.timestamp,
            detection_method=audit_result.detection_method,
            review_required=audit_result.review_required,
            error_message=audit_result.error_message,
            processing_time_ms=audit_result.processing_time_ms,
            audit_timestamp=audit_result.audit_timestamp,
        )

    @staticmethod
    def _build_violation_model(call_id: str, v: ViolationDetail) -> DetectedViolationModel:
        return DetectedViolationModel(
            call_id=call_id,
            rule_id=v.rule_id,
            policy_name=v.policy_name,
            violation_category=v.violation_category.value,
            severity=v.severity.value,
            evidence=v.evidence,
            speaker=v.speaker.value,
            timestamp=v.timestamp,
            turn_index=v.turn_index,
            detection_method=v.detection_method,
            confidence=v.confidence,
            rationale=v.rationale,
            review_required=v.review_required,
        )

    @staticmethod
    def _to_domain_result(call_row: CallModel) -> AuditResult:
        res = call_row.audit_result
        assert res is not None
        violations = [
            ViolationDetail(
                rule_id=v.rule_id,
                policy_name=v.policy_name,
                violation_category=PolicyCategory(v.violation_category),
                severity=Severity(v.severity),
                evidence=v.evidence,
                speaker=SpeakerRole(v.speaker),
                timestamp=v.timestamp,
                turn_index=v.turn_index,
                detection_method=v.detection_method,
                confidence=v.confidence,
                rationale=v.rationale,
                review_required=v.review_required,
            )
            for v in res.violations
        ]
        return AuditResult(
            call_id=res.call_id,
            audit_status=AuditStatus(res.audit_status),
            violation_detected=res.violation_detected,
            violation_category=res.violation_category,
            severity=Severity(res.severity) if res.severity else None,
            evidence=res.evidence,
            speaker=SpeakerRole(res.speaker) if res.speaker else None,
            timestamp=res.timestamp,
            detection_method=res.detection_method,
            review_required=res.review_required,
            audit_timestamp=res.audit_timestamp,
            violations=violations,
            error_message=res.error_message,
            processing_time_ms=res.processing_time_ms,
            content_hash=call_row.content_hash,
            source_type=call_row.source_type,
            masked_transcript=call_row.transcript.masked_full_text if call_row.transcript else "",
        )

    def get_audit_by_call_id(self, call_id: str) -> Optional[AuditResult]:
        """Fetch an audit result and its violations by unique call_id."""
        try:
            with self.session_factory() as session:
                call_row = session.scalar(
                    select(CallModel)
                    .options(
                        joinedload(CallModel.audit_result).joinedload(AuditResultModel.violations),
                        joinedload(CallModel.transcript),
                    )
                    .where(CallModel.call_id == call_id)
                )
                if not call_row or not call_row.audit_result:
                    return None
                return self._to_domain_result(call_row)
        except SQLAlchemyError as exc:
            raise DatabasePersistenceError(f"Failed to fetch audit for call_id={call_id}: {exc}") from exc

    def get_violations(
        self,
        call_id: Optional[str] = None,
        category: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Query detected violations with optional filtering."""
        try:
            with self.session_factory() as session:
                stmt = select(DetectedViolationModel).order_by(DetectedViolationModel.id.desc()).limit(limit)
                if call_id:
                    stmt = stmt.where(DetectedViolationModel.call_id.ilike(f"%{call_id}%"))
                if category and category != "ALL":
                    stmt = stmt.where(DetectedViolationModel.violation_category == category)
                if severity and severity != "ALL":
                    stmt = stmt.where(DetectedViolationModel.severity == severity)
                rows = session.scalars(stmt).all()
                return [
                    {
                        "id": r.id,
                        "call_id": r.call_id,
                        "rule_id": r.rule_id,
                        "policy_name": r.policy_name,
                        "violation_category": r.violation_category,
                        "severity": r.severity,
                        "evidence": r.evidence,
                        "speaker": r.speaker,
                        "timestamp": r.timestamp,
                        "turn_index": r.turn_index,
                        "detection_method": r.detection_method,
                        "confidence": r.confidence,
                        "rationale": r.rationale,
                        "review_required": r.review_required,
                        "human_review_status": r.human_review_status,
                        "reviewer_notes": r.reviewer_notes,
                    }
                    for r in rows
                ]
        except SQLAlchemyError as exc:
            raise DatabasePersistenceError(f"Failed to query violations: {exc}") from exc

    def update_violation_review(
        self, violation_id: int, human_review_status: str, reviewer_notes: str = ""
    ) -> bool:
        """Update human compliance review status for a violation and log history."""
        try:
            with self._write_lock, session_scope(self.session_factory) as session:
                row = session.get(DetectedViolationModel, violation_id)
                if not row:
                    return False
                row.human_review_status = human_review_status
                row.reviewer_notes = mask_sensitive_text(reviewer_notes)
                session.add(
                    AuditHistoryModel(
                        call_id=row.call_id,
                        event_type="HUMAN_REVIEW_UPDATED",
                        audit_status=human_review_status,
                        details_json=json.dumps({"violation_id": violation_id, "rule_id": row.rule_id}),
                    )
                )
                return True
        except SQLAlchemyError as exc:
            raise DatabasePersistenceError(f"Failed to update review status: {exc}") from exc

    def get_audit_history(
        self, search_call_id: Optional[str] = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        """Retrieve audit result summaries ordered newest-first."""
        try:
            with self.session_factory() as session:
                stmt = (
                    select(AuditResultModel, CallModel.source_type)
                    .join(CallModel, CallModel.call_id == AuditResultModel.call_id)
                    .order_by(AuditResultModel.audit_timestamp.desc(), AuditResultModel.id.desc())
                    .limit(limit)
                )
                if search_call_id:
                    stmt = stmt.where(AuditResultModel.call_id.ilike(f"%{search_call_id}%"))
                rows = session.execute(stmt).all()
                return [
                    {
                        "call_id": r.AuditResultModel.call_id,
                        "source_type": r.source_type,
                        "audit_status": r.AuditResultModel.audit_status,
                        "violation_detected": r.AuditResultModel.violation_detected,
                        "violation_category": r.AuditResultModel.violation_category,
                        "severity": r.AuditResultModel.severity,
                        "evidence": r.AuditResultModel.evidence,
                        "speaker": r.AuditResultModel.speaker,
                        "timestamp": r.AuditResultModel.timestamp,
                        "detection_method": r.AuditResultModel.detection_method,
                        "review_required": r.AuditResultModel.review_required,
                        "processing_time_ms": r.AuditResultModel.processing_time_ms,
                        "audit_timestamp": r.AuditResultModel.audit_timestamp.isoformat(),
                    }
                    for r in rows
                ]
        except SQLAlchemyError as exc:
            raise DatabasePersistenceError(f"Failed to query audit history: {exc}") from exc

    def get_history_events(self, call_id: Optional[str] = None, limit: int = 200) -> list[dict[str, Any]]:
        """Retrieve raw audit_history event log entries."""
        try:
            with self.session_factory() as session:
                stmt = select(AuditHistoryModel).order_by(AuditHistoryModel.id.desc()).limit(limit)
                if call_id:
                    stmt = stmt.where(AuditHistoryModel.call_id == call_id)
                rows = session.scalars(stmt).all()
                return [
                    {
                        "id": r.id,
                        "call_id": r.call_id,
                        "event_type": r.event_type,
                        "audit_status": r.audit_status,
                        "details": json.loads(r.details_json),
                        "created_at": r.created_at.isoformat(),
                    }
                    for r in rows
                ]
        except SQLAlchemyError as exc:
            raise DatabasePersistenceError(f"Failed to query history events: {exc}") from exc

    def get_dashboard_stats(self) -> dict[str, Any]:
        """Compute live summary metrics directly from SQLite tables (never hardcoded)."""
        try:
            with self.session_factory() as session:
                total = session.scalar(select(func.count(AuditResultModel.id))) or 0
                status_rows = session.execute(
                    select(AuditResultModel.audit_status, func.count(AuditResultModel.id)).group_by(
                        AuditResultModel.audit_status
                    )
                ).all()
                status_counts = {s: c for s, c in status_rows}

                cat_rows = session.execute(
                    select(
                        DetectedViolationModel.violation_category,
                        func.count(DetectedViolationModel.id),
                    ).group_by(DetectedViolationModel.violation_category)
                ).all()
                category_distribution = {cat: cnt for cat, cnt in cat_rows}

                sev_rows = session.execute(
                    select(DetectedViolationModel.severity, func.count(DetectedViolationModel.id)).group_by(
                        DetectedViolationModel.severity
                    )
                ).all()
                severity_distribution = {sev: cnt for sev, cnt in sev_rows}

                avg_ms = session.scalar(select(func.avg(AuditResultModel.processing_time_ms))) or 0.0
                max_ms = session.scalar(select(func.max(AuditResultModel.processing_time_ms))) or 0.0
                total_violations = session.scalar(select(func.count(DetectedViolationModel.id))) or 0

                return {
                    "total_calls": int(total),
                    "pass_calls": int(status_counts.get(AuditStatus.PASS.value, 0)),
                    "flagged_calls": int(status_counts.get(AuditStatus.FLAGGED.value, 0)),
                    "review_required_calls": int(status_counts.get(AuditStatus.REVIEW_REQUIRED.value, 0)),
                    "error_calls": int(status_counts.get(AuditStatus.ERROR.value, 0)),
                    "total_violations": int(total_violations),
                    "violation_distribution": category_distribution,
                    "severity_distribution": severity_distribution,
                    "avg_processing_time_ms": round(float(avg_ms), 3),
                    "max_processing_time_ms": round(float(max_ms), 3),
                }
        except SQLAlchemyError as exc:
            raise DatabasePersistenceError(f"Failed to compute dashboard stats: {exc}") from exc

    def list_policies(self) -> list[dict[str, Any]]:
        """Return stored policy definitions."""
        try:
            with self.session_factory() as session:
                rows = session.scalars(select(PolicyDefinitionModel).order_by(PolicyDefinitionModel.rule_id)).all()
                return [
                    {
                        "rule_id": r.rule_id,
                        "category": r.category,
                        "name": r.name,
                        "description": r.description,
                        "severity": r.severity,
                        "enabled": r.enabled,
                        "updated_at": r.updated_at.isoformat(),
                    }
                    for r in rows
                ]
        except SQLAlchemyError as exc:
            raise DatabasePersistenceError(f"Failed to list policy definitions: {exc}") from exc

"""SQLAlchemy ORM models for VoiceGuard audit persistence and history."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for VoiceGuard tables."""


class CallModel(Base):
    """Registered voice or text conversation metadata."""

    __tablename__ = "calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="manual")
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    duration_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    transcript: Mapped[Optional["TranscriptModel"]] = relationship(
        back_populates="call", uselist=False, cascade="all, delete-orphan"
    )
    audit_result: Mapped[Optional["AuditResultModel"]] = relationship(
        back_populates="call", uselist=False, cascade="all, delete-orphan"
    )
    history_events: Mapped[list["AuditHistoryModel"]] = relationship(
        back_populates="call", cascade="all, delete-orphan"
    )


class TranscriptModel(Base):
    """Masked transcript and structured speaker turns linked to a call."""

    __tablename__ = "transcripts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("calls.call_id", ondelete="CASCADE"), unique=True, nullable=False
    )
    masked_full_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    turns_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    turn_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    call: Mapped["CallModel"] = relationship(back_populates="transcript")


class AuditResultModel(Base):
    """One authoritative safety audit summary per unique call_id."""

    __tablename__ = "audit_results"
    __table_args__ = (UniqueConstraint("call_id", name="uq_audit_results_call_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("calls.call_id", ondelete="CASCADE"), nullable=False, index=True
    )
    audit_status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    violation_detected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    violation_category: Mapped[Optional[str]] = mapped_column(String(256), nullable=True, index=True)
    severity: Mapped[Optional[str]] = mapped_column(String(16), nullable=True, index=True)
    evidence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    speaker: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    timestamp: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    detection_method: Mapped[str] = mapped_column(String(64), nullable=False)
    review_required: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    processing_time_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    audit_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, index=True
    )

    call: Mapped["CallModel"] = relationship(back_populates="audit_result")
    violations: Mapped[list["DetectedViolationModel"]] = relationship(
        back_populates="audit_result", cascade="all, delete-orphan"
    )


class DetectedViolationModel(Base):
    """Individual policy findings and supporting evidence for an audit result."""

    __tablename__ = "detected_violations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    audit_result_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("audit_results.id", ondelete="CASCADE"), nullable=False, index=True
    )
    call_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("calls.call_id", ondelete="CASCADE"), nullable=False, index=True
    )
    rule_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    policy_name: Mapped[str] = mapped_column(String(256), nullable=False)
    violation_category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    evidence: Mapped[str] = mapped_column(Text, nullable=False)
    speaker: Mapped[str] = mapped_column(String(32), nullable=False)
    timestamp: Mapped[str] = mapped_column(String(64), nullable=False)
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    detection_method: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    review_required: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    human_review_status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")
    reviewer_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    audit_result: Mapped["AuditResultModel"] = relationship(back_populates="violations")


class PolicyDefinitionModel(Base):
    """Catalog of configured safety policy rules synced from policy_config.yaml."""

    __tablename__ = "policy_definitions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rule_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class AuditHistoryModel(Base):
    """Immutable log of audit events, duplicate-submission preventions, and human review updates."""

    __tablename__ = "audit_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("calls.call_id", ondelete="CASCADE"), nullable=False, index=True
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    audit_status: Mapped[str] = mapped_column(String(32), nullable=False)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    call: Mapped["CallModel"] = relationship(back_populates="history_events")

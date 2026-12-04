"""API request and response models for VoiceGuard FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from src.engine.schemas import AuditResult, SpeakerRole


class TurnInput(BaseModel):
    speaker: SpeakerRole = SpeakerRole.UNKNOWN
    text: str
    start_time: Optional[float] = Field(default=None, ge=0.0)
    end_time: Optional[float] = Field(default=None, ge=0.0)


class TextAuditRequest(BaseModel):
    call_id: Optional[str] = Field(default=None, max_length=128)
    transcript: Optional[str] = None
    turns: Optional[list[TurnInput]] = None
    source_type: str = Field(default="manual", max_length=32)
    allow_reprocess: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class BatchAuditRequest(BaseModel):
    calls: list[TextAuditRequest] = Field(min_length=1)
    max_workers: Optional[int] = Field(default=None, ge=1, le=32)
    allow_reprocess: bool = False


class AuditResponse(BaseModel):
    result: AuditResult
    duplicate_prevented: bool = False


class AudioAuditResponse(BaseModel):
    result: AuditResult
    duplicate_prevented: bool = False
    audio_metadata: dict[str, Any]
    diarization_backend: Optional[str] = None
    diarization_warning: Optional[str] = None


class BatchAuditResponse(BaseModel):
    summary: dict[str, Any]
    results: list[AuditResult]


class ReviewUpdateRequest(BaseModel):
    human_review_status: str = Field(pattern="^(PENDING|IN_REVIEW|CONFIRMED_VIOLATION|FALSE_POSITIVE|RESOLVED)$")
    reviewer_notes: str = Field(default="", max_length=1000)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    database_ok: bool
    policy_rules_loaded: int
    diarization_backend: str
    whisper_model_size: str

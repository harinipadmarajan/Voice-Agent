"""FastAPI router implementing VoiceGuard audio, text, batch, history, and stats APIs."""

from __future__ import annotations

import uuid
from typing import Any, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status

from src.api.schemas import (
    AudioAuditResponse,
    AuditResponse,
    BatchAuditRequest,
    BatchAuditResponse,
    HealthResponse,
    ReviewUpdateRequest,
    TextAuditRequest,
)
from src.audio.ingestion import AudioValidationError
from src.audio.pipeline import process_audio_to_conversation
from src.config import get_settings
from src.data.loader import DatasetLoadError, dataframe_to_conversations, read_csv_safely
from src.database.connection import check_db_health
from src.database.repository import AuditRepository, DatabasePersistenceError
from src.engine.auditor import SafetyAuditor
from src.engine.schemas import AuditResult, ConversationRecord, TranscriptTurn
from src.processing.worker import BoundedBatchProcessor

router = APIRouter()


def _get_components(request: Request) -> tuple[SafetyAuditor, AuditRepository]:
    return request.app.state.auditor, request.app.state.repository


def _to_conversation(req: TextAuditRequest) -> ConversationRecord:
    call_id = (req.call_id or f"CALL-{uuid.uuid4().hex[:12].upper()}").strip()
    if req.turns:
        turns = [
            TranscriptTurn(
                turn_index=idx,
                speaker=t.speaker,
                raw_speaker=t.speaker.value,
                text=t.text,
                start_time=t.start_time,
                end_time=t.end_time,
            )
            for idx, t in enumerate(req.turns)
        ]
        return ConversationRecord(
            call_id=call_id,
            source_type=req.source_type,
            turns=turns,
            metadata=req.metadata,
        )
    return ConversationRecord(
        call_id=call_id,
        source_type=req.source_type,
        raw_transcript=req.transcript or "",
        metadata=req.metadata,
    )


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    """Verify API, database connectivity, and loaded safety policy rules."""
    settings = get_settings()
    auditor, _ = _get_components(request)
    db_ok = False
    try:
        db_ok = check_db_health(request.app.state.db_engine)
    except Exception:
        db_ok = False
    if not db_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database health check failed.",
        )
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        database_ok=db_ok,
        policy_rules_loaded=len(auditor.policy_engine.rules),
        diarization_backend=settings.diarization_backend,
        whisper_model_size=settings.whisper_model_size,
    )


@router.post("/api/v1/audit/text", response_model=AuditResponse, tags=["Auditing"])
def audit_single_text(request: Request, payload: TextAuditRequest) -> AuditResponse:
    """Audit a single manually entered or structured text conversation."""
    auditor, repo = _get_components(request)
    conv = _to_conversation(payload)
    result = auditor.audit(conv)
    try:
        persisted, dup = repo.save_audit(conv, result, allow_reprocess=payload.allow_reprocess)
    except DatabasePersistenceError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    return AuditResponse(result=persisted, duplicate_prevented=dup)


@router.post("/api/v1/audit/batch", response_model=BatchAuditResponse, tags=["Auditing"])
def audit_batch_text(request: Request, payload: BatchAuditRequest) -> BatchAuditResponse:
    """Audit a batch of conversations concurrently using a bounded worker pool."""
    settings = get_settings()
    if len(payload.calls) > settings.max_batch_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch size ({len(payload.calls)}) exceeds limit ({settings.max_batch_size}).",
        )
    auditor, repo = _get_components(request)
    conversations = [_to_conversation(c) for c in payload.calls]
    processor = BoundedBatchProcessor(
        auditor=auditor,
        repository=repo,
        max_workers=payload.max_workers,
    )
    results, summary = processor.process_batch(
        conversations,
        allow_reprocess=payload.allow_reprocess,
        persist=True,
    )
    return BatchAuditResponse(summary=summary.to_dict(), results=results)


@router.post("/api/v1/audit/csv", response_model=BatchAuditResponse, tags=["Auditing"])
async def audit_csv_upload(
    request: Request,
    file: UploadFile = File(...),
    limit: Optional[int] = Form(default=None),
    max_workers: Optional[int] = Form(default=None),
    allow_reprocess: bool = Form(default=False),
) -> BatchAuditResponse:
    """Upload a CSV file (Bitext or custom customer-agent format) and run batch auditing."""
    settings = get_settings()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file must be a .csv file.")

    raw_bytes = await file.read()
    max_bytes = 50 * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="CSV file exceeds 50 MB upload limit.",
        )

    try:
        df, encoding = read_csv_safely(raw_bytes)
        conversations = dataframe_to_conversations(df, source_type="csv", limit=limit)
    except DatasetLoadError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    if not conversations:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="CSV contained no valid conversation records.",
        )
    if len(conversations) > settings.max_batch_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Row count ({len(conversations)}) exceeds MAX_BATCH_SIZE ({settings.max_batch_size}); specify a smaller 'limit'.",
        )

    for conv in conversations:
        conv.metadata["upload_filename"] = file.filename
        conv.metadata["detected_encoding"] = encoding

    auditor, repo = _get_components(request)
    processor = BoundedBatchProcessor(auditor=auditor, repository=repo, max_workers=max_workers)
    results, summary = processor.process_batch(conversations, allow_reprocess=allow_reprocess, persist=True)
    return BatchAuditResponse(summary=summary.to_dict(), results=results)


@router.post("/api/v1/audit/audio", response_model=AudioAuditResponse, tags=["Auditing"])
async def audit_audio_upload(
    request: Request,
    file: UploadFile = File(...),
    call_id: Optional[str] = Form(default=None),
    allow_reprocess: bool = Form(default=False),
    model_size: Optional[str] = Form(default=None),
    diarization_backend: Optional[str] = Form(default=None),
) -> AudioAuditResponse:
    """Upload a WAV recording, transcribe via faster-whisper, diarize, and run safety audit."""
    settings = get_settings()
    raw_bytes = await file.read()
    max_bytes = int(settings.max_audio_file_size_mb * 1024 * 1024)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio file exceeds {settings.max_audio_file_size_mb} MB limit.",
        )

    try:
        pipeline_out = process_audio_to_conversation(
            source=raw_bytes,
            filename=file.filename or "upload.wav",
            call_id=call_id,
            model_size=model_size,
            diarization_backend=diarization_backend,
        )
    except AudioValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    auditor, repo = _get_components(request)
    result = auditor.audit(pipeline_out.conversation)
    try:
        persisted, dup = repo.save_audit(
            pipeline_out.conversation, result, allow_reprocess=allow_reprocess
        )
    except DatabasePersistenceError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    return AudioAuditResponse(
        result=persisted,
        duplicate_prevented=dup,
        audio_metadata={
            "filename": pipeline_out.metadata.filename,
            "duration_sec": pipeline_out.metadata.duration_sec,
            "sample_rate": pipeline_out.metadata.sample_rate,
            "channels": pipeline_out.metadata.channels,
            "rms_db": pipeline_out.preprocessed.rms_db,
            "low_snr_warning": pipeline_out.preprocessed.low_snr_warning,
            "transcription_success": pipeline_out.transcription.success,
            "uncertain_segments": pipeline_out.transcription.uncertain_segment_count,
            "language": pipeline_out.transcription.language,
        },
        diarization_backend=(
            pipeline_out.diarization.backend_used if pipeline_out.diarization else None
        ),
        diarization_warning=(
            pipeline_out.diarization.warning_message if pipeline_out.diarization else None
        ),
    )


@router.get("/api/v1/audits/{call_id}", response_model=AuditResult, tags=["Results"])
def get_audit_result(request: Request, call_id: str) -> AuditResult:
    """Retrieve stored audit result and masked transcript for a specific call_id."""
    _, repo = _get_components(request)
    res = repo.get_audit_by_call_id(call_id)
    if res is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Call '{call_id}' not found.")
    return res


@router.get("/api/v1/violations", tags=["Results"])
def list_violations(
    request: Request,
    call_id: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
) -> list[dict[str, Any]]:
    """List detected violations filtered by call_id, category, or severity."""
    _, repo = _get_components(request)
    return repo.get_violations(call_id=call_id, category=category, severity=severity, limit=limit)


@router.patch("/api/v1/violations/{violation_id}/review", tags=["Results"])
def review_violation(
    request: Request, violation_id: int, payload: ReviewUpdateRequest
) -> dict[str, Any]:
    """Update human compliance review status for a detected violation."""
    _, repo = _get_components(request)
    updated = repo.update_violation_review(
        violation_id=violation_id,
        human_review_status=payload.human_review_status,
        reviewer_notes=payload.reviewer_notes,
    )
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Violation id {violation_id} not found.",
        )
    return {"updated": True, "violation_id": violation_id, "human_review_status": payload.human_review_status}


@router.get("/api/v1/history", tags=["History"])
def get_audit_history(
    request: Request,
    call_id: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
) -> list[dict[str, Any]]:
    """Retrieve historical audit summaries ordered newest-first."""
    _, repo = _get_components(request)
    return repo.get_audit_history(search_call_id=call_id, limit=limit)


@router.get("/api/v1/history/{call_id}/events", tags=["History"])
def get_call_history_events(request: Request, call_id: str) -> list[dict[str, Any]]:
    """Retrieve immutable audit event log for a given call_id."""
    _, repo = _get_components(request)
    return repo.get_history_events(call_id=call_id)


@router.get("/api/v1/stats", tags=["Analytics"])
def get_dashboard_stats(request: Request) -> dict[str, Any]:
    """Return live dashboard statistics computed from SQLite and batch processor telemetry."""
    _, repo = _get_components(request)
    stats = repo.get_dashboard_stats()
    stats["recent_batches"] = BoundedBatchProcessor.get_recent_batches()
    return stats


@router.get("/api/v1/policies", tags=["Policies"])
def get_policies(request: Request) -> list[dict[str, Any]]:
    """Return configured safety policy definitions."""
    _, repo = _get_components(request)
    return repo.list_policies()

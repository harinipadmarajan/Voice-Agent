"""End-to-end audio-to-conversation pipeline converging into the common SafetyAuditor."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Optional, Union
from pathlib import Path

from src.audio.diarization import DiarizationOutput, get_diarizer
from src.audio.ingestion import AudioMetadata, AudioValidationError, validate_wav_audio
from src.audio.preprocessing import PreprocessedAudio, preprocess_wav_audio
from src.audio.transcription import TranscriptionResult, transcribe_audio
from src.engine.schemas import ConversationRecord


@dataclass
class AudioPipelineOutput:
    """Intermediate audio processing output prior to policy auditing."""

    conversation: ConversationRecord
    metadata: AudioMetadata
    preprocessed: PreprocessedAudio
    transcription: TranscriptionResult
    diarization: Optional[DiarizationOutput] = None


def process_audio_to_conversation(
    source: Union[Path, str, bytes],
    filename: str = "audio.wav",
    call_id: Optional[str] = None,
    model_size: Optional[str] = None,
    device: Optional[str] = None,
    diarization_backend: Optional[str] = None,
) -> AudioPipelineOutput:
    """Execute Audio Upload -> Validation -> Preprocessing -> Whisper -> Diarization -> ConversationRecord.

    Raises:
        AudioValidationError: If the audio file fails validation (invalid format, corrupted, empty, oversized).
    """
    assigned_call_id = (call_id or f"AUD-{uuid.uuid4().hex[:12].upper()}").strip()
    meta = validate_wav_audio(source=source, filename=filename)
    pre = preprocess_wav_audio(source=source)
    tx = transcribe_audio(
        audio_samples=pre.samples,
        model_size=model_size,
        device=device,
        is_silent=pre.is_silent,
    )

    common_meta: dict[str, Any] = {
        "filename": meta.filename,
        "duration_sec": meta.duration_sec,
        "original_sample_rate": meta.sample_rate,
        "original_channels": meta.channels,
        "rms_db": pre.rms_db,
        "low_snr_warning": pre.low_snr_warning,
        "whisper_model": tx.model_size,
        "whisper_device": tx.device,
        "language": tx.language,
        "uncertain_segments": tx.uncertain_segment_count,
    }

    if not tx.success:
        conv = ConversationRecord(
            call_id=assigned_call_id,
            source_type="audio",
            turns=[],
            metadata={**common_meta, "transcription_status": "failed"},
            transcription_failed=True,
            error_message=tx.error_message or "Transcription failed.",
        )
        return AudioPipelineOutput(
            conversation=conv,
            metadata=meta,
            preprocessed=pre,
            transcription=tx,
            diarization=None,
        )

    diarizer = get_diarizer(backend=diarization_backend)
    diar = diarizer.assign_speakers(pre.samples, pre.sample_rate, tx.segments)

    common_meta["diarization_backend"] = diar.backend_used
    common_meta["diarization_available"] = diar.diarization_available
    if diar.warning_message:
        common_meta["diarization_warning"] = diar.warning_message

    conv = ConversationRecord(
        call_id=assigned_call_id,
        source_type="audio",
        turns=diar.turns,
        metadata={**common_meta, "transcription_status": "success"},
        transcription_failed=False,
    )
    return AudioPipelineOutput(
        conversation=conv,
        metadata=meta,
        preprocessed=pre,
        transcription=tx,
        diarization=diar,
    )

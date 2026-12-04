"""Speech-to-text transcription using faster-whisper with timestamp and uncertainty preservation."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from src.config import get_settings

_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
_MODEL_LOCK = threading.Lock()


@dataclass
class TranscribedSegment:
    """Single transcribed audio segment with timestamps and confidence metadata."""

    segment_index: int
    start_time: float
    end_time: float
    text: str
    confidence: float
    no_speech_prob: float
    avg_logprob: float
    is_uncertain: bool = False


@dataclass
class TranscriptionResult:
    """Outcome of speech-to-text transcription."""

    success: bool
    segments: list[TranscribedSegment] = field(default_factory=list)
    language: Optional[str] = None
    language_probability: Optional[float] = None
    model_size: str = "tiny"
    device: str = "cpu"
    uncertain_segment_count: int = 0
    error_message: Optional[str] = None


def _get_whisper_model(model_size: str, device: str, compute_type: str) -> Any:
    """Load and cache faster-whisper WhisperModel in a thread-safe manner."""
    from faster_whisper import WhisperModel

    resolved_device = device
    if device == "auto":
        try:
            import torch

            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            resolved_device = "cpu"

    key = (model_size, resolved_device, compute_type)
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = WhisperModel(
                model_size,
                device=resolved_device,
                compute_type=compute_type,
            )
        return _MODEL_CACHE[key]


def transcribe_audio(
    audio_samples: np.ndarray,
    model_size: Optional[str] = None,
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
    is_silent: bool = False,
) -> TranscriptionResult:
    """Transcribe normalized 16kHz mono float32 waveform using faster-whisper.

    Never treats empty/silent audio or failed transcription as a successful transcription.
    """
    settings = get_settings()
    m_size = model_size or settings.whisper_model_size
    m_device = device or settings.whisper_device
    m_compute = compute_type or settings.whisper_compute_type

    if audio_samples is None or audio_samples.size == 0 or is_silent:
        return TranscriptionResult(
            success=False,
            model_size=m_size,
            device=m_device,
            error_message="Recording contains no audible speech (silent or empty waveform).",
        )

    try:
        model = _get_whisper_model(m_size, m_device, m_compute)
        segments_iter, info = model.transcribe(
            audio_samples,
            beam_size=1,
            vad_filter=True,
            word_timestamps=False,
        )

        parsed_segments: list[TranscribedSegment] = []
        uncertain_count = 0
        for idx, seg in enumerate(segments_iter):
            text = (seg.text or "").strip()
            if not text:
                continue
            avg_lp = float(getattr(seg, "avg_logprob", -0.5))
            no_speech = float(getattr(seg, "no_speech_prob", 0.0))
            confidence = max(0.0, min(1.0, math.exp(avg_lp)))
            is_uncertain = confidence < 0.45 or no_speech > 0.60
            if is_uncertain:
                uncertain_count += 1
            parsed_segments.append(
                TranscribedSegment(
                    segment_index=idx,
                    start_time=round(float(seg.start), 3),
                    end_time=round(float(seg.end), 3),
                    text=text,
                    confidence=round(confidence, 4),
                    no_speech_prob=round(no_speech, 4),
                    avg_logprob=round(avg_lp, 4),
                    is_uncertain=is_uncertain,
                )
            )

        if not parsed_segments:
            return TranscriptionResult(
                success=False,
                language=getattr(info, "language", None),
                language_probability=round(float(getattr(info, "language_probability", 0.0)), 4),
                model_size=m_size,
                device=m_device,
                error_message="Whisper produced an empty transcript (no intelligible speech segments detected).",
            )

        return TranscriptionResult(
            success=True,
            segments=parsed_segments,
            language=getattr(info, "language", None),
            language_probability=round(float(getattr(info, "language_probability", 0.0)), 4),
            model_size=m_size,
            device=m_device,
            uncertain_segment_count=uncertain_count,
        )
    except Exception as exc:
        return TranscriptionResult(
            success=False,
            model_size=m_size,
            device=m_device,
            error_message=f"Speech transcription failed: {exc}",
        )

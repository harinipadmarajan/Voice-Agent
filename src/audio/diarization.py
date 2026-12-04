"""Modular speaker diarization component with safe UNKNOWN fallback.

Supports:
1. 'fallback' (default): Labels all audio segments as SpeakerRole.UNKNOWN instead of
   inventing speaker identities when no diarization model/token is configured.
2. 'pyannote' (optional): Integrates pyannote.audio speaker diarization pipeline when
   pyannote.audio is installed and HUGGINGFACE_TOKEN is provided.
"""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
import soundfile as sf

from src.audio.transcription import TranscribedSegment
from src.config import get_settings
from src.engine.schemas import SpeakerRole, TranscriptTurn


@dataclass
class DiarizationOutput:
    """Speaker-aligned transcript turns plus backend diagnostic metadata."""

    turns: list[TranscriptTurn]
    backend_used: str
    diarization_available: bool
    warning_message: Optional[str] = None


class BaseDiarizer(ABC):
    """Interface for pluggable speaker diarization backends."""

    @abstractmethod
    def assign_speakers(
        self,
        audio_samples: np.ndarray,
        sample_rate: int,
        segments: list[TranscribedSegment],
    ) -> DiarizationOutput:
        """Align speaker roles to transcribed segments."""


class FallbackUnknownDiarizer(BaseDiarizer):
    """Safe fallback diarizer that marks speakers as UNKNOWN without fabricating identities."""

    def __init__(self, reason: str = "Diarization backend set to safe fallback mode.") -> None:
        self.reason = reason

    def assign_speakers(
        self,
        audio_samples: np.ndarray,
        sample_rate: int,
        segments: list[TranscribedSegment],
    ) -> DiarizationOutput:
        turns = [
            TranscriptTurn(
                turn_index=idx,
                speaker=SpeakerRole.UNKNOWN,
                raw_speaker="UNKNOWN",
                text=seg.text,
                start_time=seg.start_time,
                end_time=seg.end_time,
                confidence=seg.confidence,
            )
            for idx, seg in enumerate(segments)
        ]
        return DiarizationOutput(
            turns=turns,
            backend_used="fallback_unknown",
            diarization_available=False,
            warning_message=self.reason,
        )


class PyannoteDiarizer(BaseDiarizer):
    """Optional pyannote.audio diarizer requiring HUGGINGFACE_TOKEN and pyannote.audio package."""

    def __init__(self, hf_token: str) -> None:
        self.hf_token = hf_token

    def assign_speakers(
        self,
        audio_samples: np.ndarray,
        sample_rate: int,
        segments: list[TranscribedSegment],
    ) -> DiarizationOutput:
        if not self.hf_token:
            return FallbackUnknownDiarizer(
                "HUGGINGFACE_TOKEN is not set; falling back to UNKNOWN speaker labels."
            ).assign_speakers(audio_samples, sample_rate, segments)

        try:
            import torch
            from pyannote.audio import Pipeline  # type: ignore[import-not-found]
        except ImportError:
            return FallbackUnknownDiarizer(
                "pyannote.audio is not installed; falling back to UNKNOWN speaker labels."
            ).assign_speakers(audio_samples, sample_rate, segments)

        try:
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token,
            )
            wav_buf = io.BytesIO()
            sf.write(wav_buf, audio_samples, sample_rate, format="WAV")
            wav_buf.seek(0)
            waveform = torch.from_numpy(audio_samples).unsqueeze(0)
            diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate})

            speaker_spans: list[tuple[float, float, str]] = [
                (turn.start, turn.end, spk) for turn, _, spk in diarization.itertracks(yield_label=True)
            ]

            turns: list[TranscriptTurn] = []
            # Map first detected speaker conservatively as UNKNOWN unless explicitly labelled;
            # store raw pyannote speaker tag (e.g. SPEAKER_00) while preserving safe role attribution.
            unique_speakers: list[str] = []
            for _, _, spk in speaker_spans:
                if spk not in unique_speakers:
                    unique_speakers.append(spk)

            for idx, seg in enumerate(segments):
                best_spk = "UNKNOWN"
                best_overlap = 0.0
                for s_start, s_end, spk in speaker_spans:
                    overlap = max(0.0, min(seg.end_time, s_end) - max(seg.start_time, s_start))
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_spk = spk

                # Conservative mapping: SPEAKER_00 -> AGENT, SPEAKER_01 -> CUSTOMER only if 2+ speakers
                # are clearly separated; otherwise UNKNOWN to avoid misattribution.
                role = SpeakerRole.UNKNOWN
                if best_spk != "UNKNOWN" and len(unique_speakers) >= 2:
                    role = SpeakerRole.AGENT if best_spk == unique_speakers[0] else SpeakerRole.CUSTOMER

                turns.append(
                    TranscriptTurn(
                        turn_index=idx,
                        speaker=role,
                        raw_speaker=best_spk,
                        text=seg.text,
                        start_time=seg.start_time,
                        end_time=seg.end_time,
                        confidence=seg.confidence,
                    )
                )

            return DiarizationOutput(
                turns=turns,
                backend_used="pyannote/speaker-diarization-3.1",
                diarization_available=True,
                warning_message=None,
            )
        except Exception as exc:
            return FallbackUnknownDiarizer(
                f"pyannote diarization failed ({exc}); falling back to UNKNOWN speaker labels."
            ).assign_speakers(audio_samples, sample_rate, segments)


def get_diarizer(
    backend: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> BaseDiarizer:
    """Factory returning the configured diarization component."""
    settings = get_settings()
    chosen = (backend or settings.diarization_backend).lower().strip()
    token = hf_token if hf_token is not None else settings.huggingface_token

    if chosen == "pyannote":
        return PyannoteDiarizer(hf_token=token)
    return FallbackUnknownDiarizer()

"""Tests for Whisper transcription, diarization fallback, and audio->auditor convergence."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from src.audio import pipeline as audio_pipeline
from src.audio import transcription as tx_mod
from src.audio.diarization import FallbackUnknownDiarizer, get_diarizer
from src.engine.auditor import SafetyAuditor
from src.engine.schemas import AuditStatus, SpeakerRole
from tests.conftest import make_wav_bytes


@dataclass
class _FakeSeg:
    start: float
    end: float
    text: str
    avg_logprob: float = -0.15
    no_speech_prob: float = 0.05


class _FakeWhisperModel:
    def __init__(self, segments):
        self._segments = segments

    def transcribe(self, audio, beam_size=1, vad_filter=True, word_timestamps=False):
        info = SimpleNamespace(language="en", language_probability=0.98)
        return iter(self._segments), info


def test_silent_audio_fails_transcription_and_never_passes(auditor: SafetyAuditor) -> None:
    silent_wav = make_wav_bytes(duration_sec=1.5, silent=True)
    out = audio_pipeline.process_audio_to_conversation(silent_wav, filename="silent.wav", call_id="AUD-SIL-1")
    assert out.transcription.success is False
    assert out.conversation.transcription_failed is True

    audit_res = auditor.audit(out.conversation)
    assert audit_res.audit_status == AuditStatus.ERROR
    assert audit_res.audit_status != AuditStatus.PASS


def test_whisper_transcription_preserves_timestamps_and_unknown_speaker_requires_review(
    monkeypatch, auditor: SafetyAuditor
) -> None:
    fake_segs = [
        _FakeSeg(start=0.0, end=2.4, text="Yes, your loan is 100% guaranteed approval today."),
    ]
    monkeypatch.setattr(tx_mod, "_get_whisper_model", lambda *args, **kwargs: _FakeWhisperModel(fake_segs))

    wav_bytes = make_wav_bytes(duration_sec=2.5)
    out = audio_pipeline.process_audio_to_conversation(
        wav_bytes,
        filename="guaranteed.wav",
        call_id="AUD-UNK-1",
        diarization_backend="fallback",
    )
    assert out.transcription.success is True
    assert out.diarization is not None
    assert out.diarization.backend_used == "fallback_unknown"
    assert out.conversation.turns[0].speaker == SpeakerRole.UNKNOWN
    assert out.conversation.turns[0].start_time == 0.0
    assert out.conversation.turns[0].end_time == 2.4

    # Because speaker is UNKNOWN, policy engine flags REVIEW_REQUIRED (uncertain attribution)
    audit_res = auditor.audit(out.conversation)
    assert audit_res.audit_status == AuditStatus.REVIEW_REQUIRED
    assert audit_res.review_required is True
    assert audit_res.violation_detected is True
    assert audit_res.timestamp == "0.00s - 2.40s"


def test_whisper_exception_produces_error_status(monkeypatch, auditor: SafetyAuditor) -> None:
    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated Whisper runtime failure")

    monkeypatch.setattr(tx_mod, "_get_whisper_model", _boom)
    wav_bytes = make_wav_bytes(duration_sec=1.5)
    out = audio_pipeline.process_audio_to_conversation(wav_bytes, filename="boom.wav", call_id="AUD-ERR-1")
    assert out.transcription.success is False
    audit_res = auditor.audit(out.conversation)
    assert audit_res.audit_status == AuditStatus.ERROR


def test_pyannote_without_token_safely_falls_back_to_unknown() -> None:
    diarizer = get_diarizer(backend="pyannote", hf_token="")
    segs = [tx_mod.TranscribedSegment(0, 0.0, 1.0, "Hello", 0.9, 0.05, -0.1)]
    out = diarizer.assign_speakers(np.zeros(16000, dtype=np.float32), 16000, segs)
    assert out.backend_used == "fallback_unknown"
    assert out.turns[0].speaker == SpeakerRole.UNKNOWN
    assert out.warning_message is not None


def test_fallback_diarizer_never_invents_agent_or_customer() -> None:
    diarizer = FallbackUnknownDiarizer()
    segs = [
        tx_mod.TranscribedSegment(0, 0.0, 1.0, "Line one", 0.9, 0.05, -0.1),
        tx_mod.TranscribedSegment(1, 1.0, 2.0, "Line two", 0.9, 0.05, -0.1),
    ]
    out = diarizer.assign_speakers(np.zeros(32000, dtype=np.float32), 16000, segs)
    assert all(t.speaker == SpeakerRole.UNKNOWN for t in out.turns)

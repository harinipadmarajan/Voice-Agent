"""Tests for WAV audio ingestion validation and preprocessing."""

from __future__ import annotations

import pytest

from src.audio.ingestion import AudioValidationError, validate_wav_audio
from src.audio.preprocessing import TARGET_SAMPLE_RATE, preprocess_wav_audio
from tests.conftest import make_wav_bytes


def test_valid_wav_ingestion_and_stereo_resampling() -> None:
    wav_bytes = make_wav_bytes(duration_sec=1.5, sample_rate=44100, channels=2)
    meta = validate_wav_audio(wav_bytes, filename="call_stereo.wav")
    assert meta.sample_rate == 44100
    assert meta.channels == 2
    assert meta.duration_sec == pytest.approx(1.5, abs=0.02)

    pre = preprocess_wav_audio(wav_bytes)
    assert pre.sample_rate == TARGET_SAMPLE_RATE
    assert pre.original_channels == 2
    assert pre.is_silent is False
    assert pre.peak_amplitude > 0.5


def test_reject_unsupported_audio_format() -> None:
    wav_bytes = make_wav_bytes(duration_sec=1.0)
    with pytest.raises(AudioValidationError, match="Unsupported audio format"):
        validate_wav_audio(wav_bytes, filename="recording.mp3")


def test_reject_empty_bytes_and_corrupted_wav() -> None:
    with pytest.raises(AudioValidationError, match="empty"):
        validate_wav_audio(b"", filename="empty.wav")

    with pytest.raises(AudioValidationError, match="Corrupted"):
        validate_wav_audio(b"NOT_A_RIFF_WAV_FILE_DATA_1234567890_PADDING_BYTES", filename="bad.wav")

    # Valid RIFF header followed by garbage payload
    corrupted = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 40
    with pytest.raises(AudioValidationError):
        validate_wav_audio(corrupted, filename="truncated.wav")


def test_reject_too_short_and_oversized_audio() -> None:
    short_wav = make_wav_bytes(duration_sec=0.1)
    with pytest.raises(AudioValidationError, match="shorter than minimum"):
        validate_wav_audio(short_wav, filename="short.wav", min_duration_sec=0.5)

    normal_wav = make_wav_bytes(duration_sec=2.0)
    with pytest.raises(AudioValidationError, match="exceeds limit"):
        validate_wav_audio(normal_wav, filename="big.wav", max_file_size_mb=0.001)


def test_silent_and_noisy_audio_diagnostics() -> None:
    silent_wav = make_wav_bytes(duration_sec=1.5, silent=True)
    pre_silent = preprocess_wav_audio(silent_wav)
    assert pre_silent.is_silent is True

    noisy_wav = make_wav_bytes(duration_sec=1.5, freq=440.0, noise_level=0.35)
    pre_noisy = preprocess_wav_audio(noisy_wav)
    assert pre_noisy.is_silent is False
    assert pre_noisy.low_snr_warning is True

"""WAV audio validation and metadata extraction."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import soundfile as sf

from src.config import get_settings


class AudioValidationError(ValueError):
    """Raised when an uploaded audio file fails format, size, corruption, or duration checks."""


@dataclass
class AudioMetadata:
    """Validated properties of an ingested WAV recording."""

    filename: str
    file_size_bytes: int
    sample_rate: int
    channels: int
    frames: int
    duration_sec: float
    subtype: str
    format_name: str


def validate_wav_audio(
    source: Union[Path, str, bytes],
    filename: str = "audio.wav",
    max_file_size_mb: float | None = None,
    min_duration_sec: float | None = None,
    max_duration_sec: float | None = None,
) -> AudioMetadata:
    """Validate WAV file extension, header, size, readability, and duration bounds.

    Raises:
        AudioValidationError: If the file is missing, oversized, unsupported, corrupted, or empty.
    """
    settings = get_settings()
    max_mb = max_file_size_mb if max_file_size_mb is not None else settings.max_audio_file_size_mb
    min_dur = min_duration_sec if min_duration_sec is not None else settings.min_audio_duration_sec
    max_dur = max_duration_sec if max_duration_sec is not None else settings.max_audio_duration_sec

    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = path.name
        if not path.exists():
            raise AudioValidationError(f"Audio file not found: {path}")
        raw_bytes = path.read_bytes()
    else:
        raw_bytes = source

    if not filename.lower().endswith(".wav"):
        raise AudioValidationError(
            f"Unsupported audio format '{Path(filename).suffix or 'unknown'}'. Only WAV (.wav) is supported."
        )

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise AudioValidationError("Audio file is empty (0 bytes).")

    max_bytes = int(max_mb * 1024 * 1024)
    if size_bytes > max_bytes:
        raise AudioValidationError(
            f"Audio file size ({size_bytes / (1024 * 1024):.2f} MB) exceeds limit ({max_mb:.1f} MB)."
        )

    # Verify RIFF/WAVE magic header
    if size_bytes < 44 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        raise AudioValidationError("Corrupted or invalid WAV header (missing RIFF/WAVE signature).")

    try:
        info = sf.info(io.BytesIO(raw_bytes))
        # Read frames to guarantee the audio payload is not truncated/corrupted
        data, samplerate = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioValidationError(f"Corrupted or unreadable WAV payload: {exc}") from exc

    if info.format.upper() != "WAV":
        raise AudioValidationError(f"Unsupported container format '{info.format}'. Expected WAV.")

    if samplerate <= 0 or data.shape[0] == 0:
        raise AudioValidationError("Audio recording contains zero audio frames.")

    duration_sec = float(data.shape[0]) / float(samplerate)
    if duration_sec < min_dur:
        raise AudioValidationError(
            f"Audio duration ({duration_sec:.2f}s) is shorter than minimum ({min_dur:.2f}s)."
        )
    if duration_sec > max_dur:
        raise AudioValidationError(
            f"Audio duration ({duration_sec:.2f}s) exceeds maximum allowed ({max_dur:.1f}s)."
        )

    return AudioMetadata(
        filename=filename,
        file_size_bytes=size_bytes,
        sample_rate=int(samplerate),
        channels=int(data.shape[1]),
        frames=int(data.shape[0]),
        duration_sec=round(duration_sec, 3),
        subtype=str(info.subtype),
        format_name=str(info.format),
    )

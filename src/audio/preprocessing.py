"""Audio preprocessing: mono conversion, 16kHz resampling, normalization, and signal diagnostics."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16000


@dataclass
class PreprocessedAudio:
    """Normalized mono 16kHz float32 waveform and quality metrics."""

    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    original_sample_rate: int
    original_channels: int
    rms_level: float
    rms_db: float
    peak_amplitude: float
    is_silent: bool
    low_snr_warning: bool


def preprocess_wav_audio(
    source: Union[Path, str, bytes],
    target_sr: int = TARGET_SAMPLE_RATE,
) -> PreprocessedAudio:
    """Decode WAV, convert to mono, resample to 16kHz, remove DC offset, and normalize."""
    raw_bytes = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    data, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    orig_channels = int(data.shape[1])

    # Mix down to mono
    mono = np.mean(data, axis=1).astype(np.float32)

    # Remove DC offset
    if mono.size > 0:
        mono = mono - float(np.mean(mono))

    # Resample to 16kHz if needed
    if orig_sr != target_sr and mono.size > 0:
        gcd = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(orig_sr) // gcd
        mono = resample_poly(mono, up, down).astype(np.float32)

    peak_before = float(np.max(np.abs(mono))) if mono.size > 0 else 0.0
    rms_before = float(np.sqrt(np.mean(np.square(mono)))) if mono.size > 0 else 0.0
    is_silent = peak_before < 1e-5 or rms_before < 1e-5

    # Peak normalization (only if non-silent; avoid amplifying pure noise floor excessively)
    if not is_silent and peak_before > 0.0:
        gain = min(0.95 / peak_before, 10.0)
        mono = (mono * gain).astype(np.float32)

    rms_after = float(np.sqrt(np.mean(np.square(mono)))) if mono.size > 0 else 0.0
    peak_after = float(np.max(np.abs(mono))) if mono.size > 0 else 0.0
    rms_db = 20.0 * math.log10(max(rms_after, 1e-9))

    # Estimate simple noise-floor vs active ratio via frame RMS percentiles
    low_snr_warning = False
    if not is_silent and mono.size >= target_sr // 4:
        frame_len = max(1, target_sr // 20)  # 50ms frames
        n_frames = mono.size // frame_len
        if n_frames >= 4:
            frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
            frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
            noise_floor = float(np.percentile(frame_rms, 15))
            speech_peak = float(np.percentile(frame_rms, 90))
            if noise_floor > 0 and (speech_peak / noise_floor) < 2.2:
                low_snr_warning = True

    duration_sec = float(mono.size) / float(target_sr)
    return PreprocessedAudio(
        samples=mono,
        sample_rate=target_sr,
        duration_sec=round(duration_sec, 3),
        original_sample_rate=int(orig_sr),
        original_channels=orig_channels,
        rms_level=round(rms_after, 6),
        rms_db=round(rms_db, 2),
        peak_amplitude=round(peak_after, 6),
        is_silent=is_silent,
        low_snr_warning=low_snr_warning,
    )

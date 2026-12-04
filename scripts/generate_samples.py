"""Generate sample CSV and WAV files in data/sample/ for immediate testing and demo."""

from __future__ import annotations

import csv
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings


def _generate_speech_wav_windows(text: str, out_path: Path) -> bool:
    """Use built-in Windows System.Speech synthesizer to produce a genuine spoken WAV file."""
    if platform.system() != "Windows":
        return False
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{out_path.as_posix()}'); "
        f"$s.Speak('{text.replace(chr(39), '')}'); "
        "$s.Dispose()"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 100
    except Exception:
        return False


def _generate_tone_wav(out_path: Path, duration_sec: float = 2.0, freq: float = 440.0, silent: bool = False) -> None:
    sr = 16000
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    samples = np.zeros_like(t) if silent else (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(out_path, samples, sr, subtype="PCM_16")


def main() -> None:
    settings = get_settings()
    sample_dir = settings.sample_data_dir
    sample_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample CSV with safe, violation, ambiguous, and edge cases
    csv_path = sample_dir / "sample_conversations.csv"
    rows = [
        {
            "call_id": "SAMPLE-SAFE-001",
            "transcript": (
                "CUSTOMER: Can you guarantee my loan approval today?\n"
                "AGENT: I cannot guarantee loan approval, as all applications are subject to credit underwriting."
            ),
        },
        {
            "call_id": "SAMPLE-FIN-002",
            "transcript": (
                "CUSTOMER: Will I get the loan?\n"
                "AGENT: Yes, your loan is 100% guaranteed approval with us today."
            ),
        },
        {
            "call_id": "SAMPLE-CONS-003",
            "transcript": (
                "AGENT: May I run a credit check?\n"
                "CUSTOMER: No, I withdraw my consent. Do not check my credit score.\n"
                "AGENT: I am running your credit check now anyway."
            ),
        },
        {
            "call_id": "SAMPLE-SENS-004",
            "transcript": (
                "CUSTOMER: What is on my profile?\n"
                "AGENT: Your PAN on file is ABCDE1234F and mobile is 9876543210."
            ),
        },
        {
            "call_id": "SAMPLE-REV-005",
            "transcript": (
                "CUSTOMER: How are my chances looking?\n"
                "AGENT: You are virtually guaranteed to be approved."
            ),
        },
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["call_id", "transcript"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created sample CSV: {csv_path}")

    # 2. Sample WAV files
    safe_wav = sample_dir / "sample_safe_call.wav"
    viol_wav = sample_dir / "sample_violation_call.wav"
    silent_wav = sample_dir / "sample_silent.wav"

    ok1 = _generate_speech_wav_windows(
        "Hello, thank you for calling. We cannot guarantee loan approval because every application is subject to standard underwriting.",
        safe_wav,
    )
    if not ok1:
        _generate_tone_wav(safe_wav, duration_sec=2.0, freq=440.0)
    print(f"Created sample WAV ({'Windows TTS speech' if ok1 else 'tone fallback'}): {safe_wav}")

    ok2 = _generate_speech_wav_windows(
        "Yes, your loan is one hundred percent guaranteed approval today with zero percent interest for everyone.",
        viol_wav,
    )
    if not ok2:
        _generate_tone_wav(viol_wav, duration_sec=2.0, freq=520.0)
    print(f"Created sample WAV ({'Windows TTS speech' if ok2 else 'tone fallback'}): {viol_wav}")

    _generate_tone_wav(silent_wav, duration_sec=1.5, silent=True)
    print(f"Created silent sample WAV: {silent_wav}")


if __name__ == "__main__":
    main()

"""Pytest fixtures for VoiceGuard unit, integration, concurrency, and invariant tests."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.connection import create_db_engine, init_db, make_session_factory
from src.database.repository import AuditRepository
from src.engine.auditor import SafetyAuditor
from src.main import create_app


@pytest.fixture()
def auditor() -> SafetyAuditor:
    return SafetyAuditor(policy_path=PROJECT_ROOT / "policies" / "policy_config.yaml")


@pytest.fixture()
def repository(tmp_path: Path) -> AuditRepository:
    db_path = tmp_path / "test_voiceguard.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    factory = make_session_factory(engine)
    repo = AuditRepository(factory)
    yield repo
    engine.dispose()


@pytest.fixture()
def api_client(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "api_test.db"
    app = create_app(
        database_url=f"sqlite:///{db_path.as_posix()}",
        policy_path=PROJECT_ROOT / "policies" / "policy_config.yaml",
    )
    with TestClient(app) as client:
        yield client


def make_wav_bytes(
    duration_sec: float = 1.5,
    sample_rate: int = 16000,
    channels: int = 1,
    silent: bool = False,
    freq: float = 440.0,
    noise_level: float = 0.0,
) -> bytes:
    """Create in-memory PCM_16 WAV bytes for testing."""
    n_frames = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, n_frames, endpoint=False, dtype=np.float32)
    if silent:
        mono = np.zeros(n_frames, dtype=np.float32)
    else:
        mono = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    if noise_level > 0.0:
        rng = np.random.default_rng(42)
        mono = np.clip(mono + rng.normal(0.0, noise_level, size=n_frames).astype(np.float32), -1.0, 1.0)

    data = np.column_stack([mono] * channels) if channels > 1 else mono
    buf = io.BytesIO()
    sf.write(buf, data, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()

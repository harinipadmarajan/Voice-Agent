"""Application configuration loaded from environment variables with safe defaults."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load .env if present without overriding explicit environment variables
load_dotenv(override=False)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    """Centralized typed configuration for VoiceGuard."""

    app_name: str = Field(default_factory=lambda: os.getenv("APP_NAME", "VoiceGuard"))
    app_env: str = Field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    api_host: str = Field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = Field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    streamlit_port: int = Field(default_factory=lambda: int(os.getenv("STREAMLIT_PORT", "8501")))
    api_base_url: str = Field(default_factory=lambda: os.getenv("API_BASE_URL", "http://localhost:8000"))

    database_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{(PROJECT_ROOT / 'voiceguard.db').as_posix()}"
        )
    )
    policy_config_path: Path = Field(
        default_factory=lambda: Path(
            os.getenv("POLICY_CONFIG_PATH", str(PROJECT_ROOT / "policies" / "policy_config.yaml"))
        )
    )

    # Audio & Transcription
    whisper_model_size: str = Field(default_factory=lambda: os.getenv("WHISPER_MODEL_SIZE", "tiny"))
    whisper_device: str = Field(default_factory=lambda: os.getenv("WHISPER_DEVICE", "cpu"))
    whisper_compute_type: str = Field(default_factory=lambda: os.getenv("WHISPER_COMPUTE_TYPE", "int8"))
    max_audio_file_size_mb: float = Field(
        default_factory=lambda: float(os.getenv("MAX_AUDIO_FILE_SIZE_MB", "50"))
    )
    max_audio_duration_sec: float = Field(
        default_factory=lambda: float(os.getenv("MAX_AUDIO_DURATION_SEC", "1800"))
    )
    min_audio_duration_sec: float = Field(
        default_factory=lambda: float(os.getenv("MIN_AUDIO_DURATION_SEC", "0.5"))
    )

    # Optional speaker diarization
    diarization_backend: str = Field(
        default_factory=lambda: os.getenv("DIARIZATION_BACKEND", "fallback")
    )
    huggingface_token: str = Field(
        default_factory=lambda: os.getenv("HUGGINGFACE_TOKEN", "")
    )

    # Concurrency & Batch processing
    max_workers: int = Field(default_factory=lambda: max(1, int(os.getenv("MAX_WORKERS", "4"))))
    max_batch_size: int = Field(default_factory=lambda: max(1, int(os.getenv("MAX_BATCH_SIZE", "5000"))))
    job_max_retries: int = Field(default_factory=lambda: max(0, int(os.getenv("JOB_MAX_RETRIES", "2"))))
    retry_backoff_sec: float = Field(
        default_factory=lambda: max(0.0, float(os.getenv("RETRY_BACKOFF_SEC", "0.1")))
    )

    # Data paths
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    synthetic_data_dir: Path = PROJECT_ROOT / "data" / "synthetic"
    sample_data_dir: Path = PROJECT_ROOT / "data" / "sample"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

"""Structured logging configuration with automatic sensitive-data masking."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from src.engine.evidence import mask_sensitive_text


class StructuredMaskingFormatter(logging.Formatter):
    """Formats log records as JSON lines and masks sensitive PII patterns."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": mask_sensitive_text(record.getMessage()),
        }
        if hasattr(record, "call_id") and record.call_id:
            payload["call_id"] = record.call_id
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            safe_extra = {
                k: mask_sensitive_text(str(v)) if isinstance(v, str) else v
                for k, v in record.extra_data.items()
            }
            payload["context"] = safe_extra
        if record.exc_info:
            payload["exception"] = mask_sensitive_text(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger for VoiceGuard structured JSON output."""
    root = logging.getLogger("voiceguard")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(numeric_level)

    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredMaskingFormatter())
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.setFormatter(StructuredMaskingFormatter())
            handler.setLevel(numeric_level)

    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Get a module-scoped VoiceGuard logger."""
    return logging.getLogger(f"voiceguard.{name}")

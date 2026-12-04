"""FastAPI application factory and Uvicorn entrypoint for VoiceGuard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI

from src.api.routes import router
from src.config import get_settings
from src.database.connection import create_db_engine, init_db, make_session_factory
from src.database.repository import AuditRepository
from src.engine.auditor import SafetyAuditor
from src.logging_config import configure_logging, get_logger

logger = get_logger("main")


def create_app(
    database_url: Optional[str] = None,
    policy_path: Optional[Path] = None,
) -> FastAPI:
    """Create and configure a FastAPI VoiceGuard application instance."""
    settings = get_settings()
    configure_logging(settings.log_level)

    engine = create_db_engine(database_url or settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)
    repository = AuditRepository(session_factory)
    auditor = SafetyAuditor(policy_path=policy_path or settings.policy_config_path)
    repository.sync_policy_definitions(auditor.policy_engine.get_policy_definitions())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("VoiceGuard API initialized and policy definitions synchronized.")
        yield
        app.state.db_engine.dispose()

    app = FastAPI(
        title="VoiceGuard — AI Voice Agent Safety & Invariant Verification API",
        description=(
            "Enterprise compliance auditing API for AI voice agents. Supports WAV audio "
            "transcription/diarization, CSV/Bitext batch ingestion, contextual policy auditing, "
            "evidence extraction, and SQLite audit history."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.db_engine = engine
    app.state.session_factory = session_factory
    app.state.repository = repository
    app.state.auditor = auditor
    app.include_router(router)
    return app


app = create_app()

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "src.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )

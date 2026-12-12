import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.deps import close_http_client, init_http_client
from app.api.v1.router import api_router
from app.core.config import settings
from app.core.logging_utils import configure_logging
from app.db.session import SessionLocal, engine
from app.exception_handlers import register_exception_handlers
from app.middleware.request_id import RequestIDMiddleware
from app.middleware.upload_size import limit_upload_body
from app.services.document import recover_stale_pending_documents

logger = logging.getLogger(__name__)


async def _recover_stale_documents() -> None:
    try:
        async with SessionLocal() as session:
            recovered_count = await recover_stale_pending_documents(
                session=session,
                timeout_seconds=settings.document_pending_timeout_seconds,
            )

        logger.info(
            "Document recovery completed. Recovered %s stale document(s).",
            recovered_count,
        )

    except Exception:
        logger.exception("Document recovery failed. The application will continue running.")


async def _periodic_document_recovery() -> None:
    while True:
        await asyncio.sleep(settings.document_recovery_interval_seconds)
        await _recover_stale_documents()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()

    if settings.embedding_provider == "gemini" and not settings.has_gemini_api_key:
        logger.warning(
            "GEMINI_API_KEY is not configured. AI document ingestion and workspace chat "
            "work only when a valid Gemini API token is set."
        )

    app.state.http_client = init_http_client()
    recovery_task: asyncio.Task[None] | None = None

    try:
        await _recover_stale_documents()

        recovery_task = asyncio.create_task(
            _periodic_document_recovery(),
            name="periodic-document-recovery",
        )

        yield
    finally:
        if recovery_task is not None:
            recovery_task.cancel()

            with suppress(asyncio.CancelledError):
                await recovery_task

        await close_http_client()
        await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.project_name,
        debug=False,
        openapi_url=f"{settings.api_v1_prefix}/openapi.json",
        docs_url=None if settings.environment == "production" else "/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    app.add_middleware(limit_upload_body)

    if settings.backend_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.backend_cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "X-Request-ID",
            ],
            expose_headers=[
                "Retry-After",
                "X-Request-ID",
            ],
        )

    app.add_middleware(RequestIDMiddleware)

    app.include_router(api_router, prefix=settings.api_v1_prefix)
    register_exception_handlers(app)

    return app


app = create_app()

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import settings
from app.core.logging_utils import configure_logging
from app.db.session import engine
from app.exception_handlers import register_exception_handlers
from app.middleware.request_id import RequestIDMiddleware
from app.middleware.upload_size import limit_upload_body

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    if settings.embedding_provider == "gemini" and not settings.has_gemini_api_key:
        logger.warning(
            "GEMINI_API_KEY is not configured. AI document ingestion and workspace chat "
            "work only when a valid Gemini API token is set."
        )
    yield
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
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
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

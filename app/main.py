import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import settings
from app.db.session import SessionLocal, engine
from app.exception_handlers import register_exception_handlers
from app.services.document import recover_stale_pending_documents

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        try:
            async with SessionLocal() as session:
                recovered_count = await recover_stale_pending_documents(
                    session=session,
                    timeout_seconds=settings.document_pending_timeout_seconds,
                )

            logger.info(
                "Startup document recovery completed. Recovered %s stale document(s).",
                recovered_count,
            )

        except Exception:
            logger.exception(
                "Startup document recovery failed. The application will continue starting."
            )

        yield

    finally:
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

    if settings.backend_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.backend_cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
        )

    app.include_router(api_router, prefix=settings.api_v1_prefix)
    register_exception_handlers(app)

    return app


app = create_app()

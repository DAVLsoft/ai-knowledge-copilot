from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt.exceptions import InvalidTokenError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import UnauthorizedError
from app.core.security import decode_access_token
from app.db.session import SessionLocal, get_session
from app.models.document_chunk import EMBEDDING_DIMENSIONS
from app.models.user import User
from app.services.ai import (
    AIService,
    BatchedEmbeddingService,
    DeterministicEmbeddingProvider,
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    PgVectorAIService,
)
from app.services.storage import LocalStorage, StorageBackend
from app.services.user import get_user

SessionDep = Annotated[AsyncSession, Depends(get_session)]


def get_storage() -> StorageBackend:
    return LocalStorage(settings.uploads_dir)


@lru_cache
def get_embedding_service() -> BatchedEmbeddingService:
    provider: EmbeddingProvider
    if settings.embedding_provider == "gemini":
        api_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
        provider = GeminiEmbeddingProvider(
            api_key=api_key,
            model=settings.gemini_embedding_model,
            dimensions=EMBEDDING_DIMENSIONS,
            base_url=settings.gemini_base_url,
            timeout_seconds=settings.embedding_timeout_seconds,
        )
    else:
        provider = DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS)

    return BatchedEmbeddingService(
        provider=provider,
        batch_size=settings.embedding_batch_size,
        dimensions=EMBEDDING_DIMENSIONS,
        max_retries=settings.embedding_max_retries,
        base_delay_seconds=settings.embedding_retry_base_delay,
    )


@lru_cache
def get_ai_service() -> AIService:
    # Stateless: sessions are opened per operation, so one instance serves all requests
    # and background ingestion tasks.
    return PgVectorAIService(session_factory=SessionLocal, embedder=get_embedding_service())


StorageDep = Annotated[StorageBackend, Depends(get_storage)]
AIServiceDep = Annotated[AIService, Depends(get_ai_service)]

bearer_scheme = HTTPBearer(auto_error=False)


async def get_current_user(
    session: SessionDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> User:
    unauthorized = UnauthorizedError("Could not validate credentials")
    if credentials is None:
        raise unauthorized
    try:
        user_id = decode_access_token(credentials.credentials)
    except InvalidTokenError as exc:
        raise unauthorized from exc
    user = await get_user(session, user_id)
    if user is None or not user.is_active:
        raise unauthorized
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]

from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt.exceptions import InvalidTokenError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import NotFoundError, UnauthorizedError
from app.core.security import decode_access_token
from app.db.session import SessionLocal, get_session
from app.models.document_chunk import EMBEDDING_DIMENSIONS
from app.models.refresh_session import RefreshSession
from app.models.user import User
from app.models.workspace import Workspace
from app.services.ai import (
    AIConfigurationError,
    AIService,
    BatchedEmbeddingService,
    DeterministicEmbeddingProvider,
    DeterministicLLMProvider,
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    GeminiLLMProvider,
    LLMProvider,
    PgVectorAIService,
    RecursiveTextChunker,
)
from app.services.storage import LocalStorage, StorageBackend
from app.services.user import get_user
from app.services.workspace import get_owned_workspace

SessionDep = Annotated[AsyncSession, Depends(get_session)]


@dataclass(frozen=True)
class AuthenticatedUser:
    user: User
    session_id: UUID


@dataclass
class _HttpClientState:
    client: httpx.AsyncClient | None = None


_http_client_state = _HttpClientState()


def _clear_ai_caches() -> None:
    get_ai_service.cache_clear()
    get_embedding_service.cache_clear()
    get_llm_provider.cache_clear()


def get_http_client() -> httpx.AsyncClient:
    if _http_client_state.client is None or _http_client_state.client.is_closed:
        _http_client_state.client = httpx.AsyncClient()
    return _http_client_state.client


def init_http_client() -> httpx.AsyncClient:
    _clear_ai_caches()
    return get_http_client()


async def close_http_client() -> None:
    client = _http_client_state.client
    _http_client_state.client = None
    _clear_ai_caches()
    if client is not None and not client.is_closed:
        await client.aclose()


def get_storage() -> StorageBackend:
    return LocalStorage(settings.uploads_dir)


@lru_cache
def get_embedding_service() -> BatchedEmbeddingService:
    provider: EmbeddingProvider
    if settings.embedding_provider == "gemini":
        if not settings.has_gemini_api_key or settings.gemini_api_key is None:
            raise AIConfigurationError
        provider = GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.gemini_embedding_model,
            dimensions=EMBEDDING_DIMENSIONS,
            base_url=settings.gemini_base_url,
            timeout_seconds=settings.embedding_timeout_seconds,
            http_client=get_http_client(),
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
def get_llm_provider() -> LLMProvider:
    if settings.embedding_provider == "gemini":
        if not settings.has_gemini_api_key or settings.gemini_api_key is None:
            raise AIConfigurationError
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.gemini_llm_model,
            base_url=settings.gemini_base_url,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_output_tokens,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            base_delay_seconds=settings.llm_retry_base_delay,
            http_client=get_http_client(),
        )
    return DeterministicLLMProvider()


@lru_cache
def get_ai_service() -> AIService:
    # Stateless: sessions are opened per operation, so one instance serves all requests
    # and background ingestion tasks.
    return PgVectorAIService(
        session_factory=SessionLocal,
        embedder=get_embedding_service(),
        llm=get_llm_provider(),
        chunker=RecursiveTextChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ),
        top_k=settings.retrieval_top_k,
        min_similarity=settings.retrieval_min_similarity,
        dedup_threshold=settings.retrieval_dedup_threshold,
        candidate_multiplier=settings.retrieval_candidate_multiplier,
        max_history_messages=settings.llm_max_history_messages,
        max_history_chars=settings.llm_max_history_chars,
    )


StorageDep = Annotated[StorageBackend, Depends(get_storage)]
AIServiceDep = Annotated[AIService, Depends(get_ai_service)]

bearer_scheme = HTTPBearer(auto_error=False)


async def get_current_auth(
    session: SessionDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> AuthenticatedUser:
    unauthorized = UnauthorizedError("Could not validate credentials")

    if credentials is None:
        raise unauthorized

    try:
        payload = decode_access_token(credentials.credentials)
    except InvalidTokenError as exc:
        raise unauthorized from exc

    user = await get_user(session, payload.user_id)

    if user is None or not user.is_active:
        raise unauthorized

    result = await session.execute(
        select(RefreshSession.id)
        .where(
            RefreshSession.session_id == payload.session_id,
            RefreshSession.user_id == payload.user_id,
            RefreshSession.revoked_at.is_(None),
            RefreshSession.expires_at > datetime.now(UTC),
        )
        .limit(1)
    )

    if result.scalar_one_or_none() is None:
        raise unauthorized

    return AuthenticatedUser(
        user=user,
        session_id=payload.session_id,
    )


async def get_current_user(auth: Annotated[AuthenticatedUser, Depends(get_current_auth)]) -> User:
    return auth.user


CurrentAuth = Annotated[AuthenticatedUser, Depends(get_current_auth)]
CurrentUser = Annotated[User, Depends(get_current_user)]


async def require_owned_workspace(
    workspace_id: UUID, session: SessionDep, user: CurrentUser
) -> Workspace:
    workspace = await get_owned_workspace(
        session=session, workspace_id=workspace_id, owner_id=user.id
    )
    if workspace is None:
        raise NotFoundError("Workspace not found")

    return workspace


OwnedWorkspace = Annotated[Workspace, Depends(require_owned_workspace)]

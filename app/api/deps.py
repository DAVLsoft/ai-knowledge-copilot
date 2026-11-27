
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from typing import Annotated
from uuid import UUID

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt.exceptions import InvalidTokenError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import UnauthorizedError
from app.core.security import decode_access_token
from app.db.session import get_session
from app.models.refresh_session import RefreshSession
from app.models.user import User
from app.services.ai import AIService, StubAIService
from app.services.storage import LocalStorage, StorageBackend
from app.services.user import get_user

SessionDep = Annotated[AsyncSession, Depends(get_session)]


@dataclass(frozen=True)
class AuthenticatedUser:
    user: User
    session_id: UUID


def get_storage() -> StorageBackend:
    return LocalStorage(settings.upload_dir)


@lru_cache
def get_ai_service() -> AIService:
    return StubAIService()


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

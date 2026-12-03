import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import UnauthorizedError, UserAlreadyExistsError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    hash_password,
    hash_refresh_token,
    verify_password,
)
from app.models.refresh_session import RefreshSession
from app.models.user import User
from app.models.workspace import Workspace
from app.schemas.auth import RegisterRequest
from app.services.user import get_user_by_email, get_user_by_username


@dataclass(frozen=True)
class AuthTokenPair:
    access_token: str
    refresh_token: str
    expires_in: int


async def _lock_auth_session(
    session: AsyncSession,
    session_id: uuid.UUID,
) -> None:
    """Acquire a transaction-level lock for an authentication session."""
    lock_key = int.from_bytes(
        hashlib.blake2b(session_id.bytes, digest_size=8).digest(),
        byteorder="big",
        signed=True,
    )

    await session.execute(select(func.pg_advisory_xact_lock(lock_key)))


def is_duplicate_identity(exc: IntegrityError) -> bool:
    original = exc.orig
    cause = getattr(original, "__cause__", None)

    sqlstate = getattr(original, "sqlstate", None) or getattr(cause, "sqlstate", None)
    constraint_name = getattr(original, "constraint_name", None) or getattr(
        cause, "constraint_name", None
    )

    return sqlstate == "23505" and constraint_name in {"ix_users_email", "ix_users_username"}


async def register_user(session: AsyncSession, data: RegisterRequest) -> User:
    email = data.email.lower()

    if (
        await get_user_by_email(session, email)
        or await get_user_by_username(session, data.username)
        or await get_user_by_email(session, data.username)
        or await get_user_by_username(session, email)
    ):
        raise UserAlreadyExistsError("Username or email already registered")

    user = User(
        id=uuid.uuid4(),
        email=email,
        username=data.username,
        hashed_password=await hash_password(data.password.get_secret_value()),
    )

    user.workspaces = [Workspace(name="My Workspace")]
    session.add(user)

    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        if is_duplicate_identity(exc):
            raise UserAlreadyExistsError("Username or email already registered") from exc
        raise

    await session.refresh(user)
    return user


async def authenticate_user(
    session: AsyncSession,
    identifier: str,
    password: str,
) -> User:
    identifier = identifier.strip()

    if "@" in identifier:
        user = await get_user_by_email(session, identifier.lower())
    else:
        user = await get_user_by_username(session, identifier.lower())

    if user is None:
        raise UnauthorizedError("Invalid username or password")

    valid_password = await verify_password(password, user.hashed_password)

    if not valid_password or not user.is_active:
        raise UnauthorizedError("Invalid username or password")

    return user


async def create_auth_session(
    session: AsyncSession,
    user: User,
) -> AuthTokenPair:
    now = datetime.now(UTC)
    session_id = uuid.uuid4()

    refresh_token = create_refresh_token()
    refresh_expires_at = now + timedelta(days=settings.jwt_refresh_token_expire_days)

    refresh_session = RefreshSession(
        session_id=session_id,
        user_id=user.id,
        token_hash=hash_refresh_token(refresh_token),
        expires_at=refresh_expires_at,
    )

    session.add(refresh_session)

    try:
        await session.commit()
    except Exception:
        await session.rollback()
        raise

    access_token = create_access_token(
        user_id=user.id,
        session_id=session_id,
    )

    return AuthTokenPair(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=settings.jwt_access_token_expire_minutes * 60,
    )


async def refresh_auth_session(
    session: AsyncSession,
    refresh_token: str,
) -> AuthTokenPair:
    now = datetime.now(UTC)
    token_hash = hash_refresh_token(refresh_token)

    result = await session.execute(
        select(RefreshSession.session_id).where(RefreshSession.token_hash == token_hash)
    )
    session_id = result.scalar_one_or_none()

    if session_id is None:
        raise UnauthorizedError(
            "Invalid refresh token",
            include_bearer_challenge=False,
        )

    await _lock_auth_session(session, session_id)

    refresh_session_result = await session.execute(
        select(RefreshSession).where(RefreshSession.token_hash == token_hash).with_for_update()
    )
    refresh_session = refresh_session_result.scalar_one_or_none()

    if refresh_session is None:
        raise UnauthorizedError(
            "Invalid refresh token",
            include_bearer_challenge=False,
        )

    if refresh_session.revoked_at is not None:
        raise UnauthorizedError(
            "Refresh session has been revoked",
            include_bearer_challenge=False,
        )

    if refresh_session.consumed_at is not None:
        await session.execute(
            update(RefreshSession)
            .where(
                RefreshSession.session_id == refresh_session.session_id,
                RefreshSession.user_id == refresh_session.user_id,
                RefreshSession.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
        await session.commit()
        raise UnauthorizedError(
            "Refresh token reuse detected",
            include_bearer_challenge=False,
        )

    if refresh_session.expires_at <= now:
        raise UnauthorizedError(
            "Refresh token has expired",
            include_bearer_challenge=False,
        )

    refresh_session.consumed_at = now

    new_refresh_token = create_refresh_token()
    new_refresh_session_id = uuid.uuid4()

    new_refresh_session = RefreshSession(
        id=new_refresh_session_id,
        session_id=refresh_session.session_id,
        user_id=refresh_session.user_id,
        token_hash=hash_refresh_token(new_refresh_token),
        expires_at=now + timedelta(days=settings.jwt_refresh_token_expire_days),
    )

    refresh_session.replaced_by_token_id = new_refresh_session_id
    session.add(new_refresh_session)

    try:
        await session.commit()
    except Exception:
        await session.rollback()
        raise

    access_token = create_access_token(
        user_id=refresh_session.user_id,
        session_id=refresh_session.session_id,
    )

    return AuthTokenPair(
        access_token=access_token,
        refresh_token=new_refresh_token,
        expires_in=settings.jwt_access_token_expire_minutes * 60,
    )


async def revoke_auth_session(
    session: AsyncSession,
    user_id: uuid.UUID,
    session_id: uuid.UUID,
) -> None:
    now = datetime.now(UTC)

    try:
        await _lock_auth_session(session, session_id)

        await session.execute(
            update(RefreshSession)
            .where(
                RefreshSession.user_id == user_id,
                RefreshSession.session_id == session_id,
                RefreshSession.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )

        await session.commit()

    except Exception:
        await session.rollback()
        raise


async def revoke_auth_session_by_refresh_token(
    session: AsyncSession,
    refresh_token: str,
) -> None:
    now = datetime.now(UTC)
    token_hash = hash_refresh_token(refresh_token)

    try:
        identity_result = await session.execute(
            select(
                RefreshSession.session_id,
                RefreshSession.user_id,
            ).where(RefreshSession.token_hash == token_hash)
        )
        token_identity = identity_result.one_or_none()

        if token_identity is None:
            raise UnauthorizedError(
                "Invalid refresh token",
                include_bearer_challenge=False,
            )

        session_id, user_id = token_identity

        await _lock_auth_session(session, session_id)

        refresh_session_result = await session.execute(
            select(RefreshSession).where(RefreshSession.token_hash == token_hash).with_for_update()
        )
        refresh_session = refresh_session_result.scalar_one_or_none()

        if refresh_session is None:
            raise UnauthorizedError(
                "Invalid refresh token",
                include_bearer_challenge=False,
            )

        if refresh_session.revoked_at is not None:
            raise UnauthorizedError(
                "Refresh session has been revoked",
                include_bearer_challenge=False,
            )

        if refresh_session.expires_at <= now:
            raise UnauthorizedError(
                "Refresh token has expired",
                include_bearer_challenge=False,
            )

        await session.execute(
            update(RefreshSession)
            .where(
                RefreshSession.user_id == user_id,
                RefreshSession.session_id == session_id,
                RefreshSession.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )

        await session.commit()

    except Exception:
        await session.rollback()
        raise

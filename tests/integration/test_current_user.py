import uuid
from datetime import UTC, datetime

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_auth
from app.core.security import create_access_token
from app.models.refresh_session import RefreshSession
from app.services.auth import create_auth_session
from tests.integration.factories import create_user


def _bearer(token: str) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


async def test_valid_token_returns_user(db_session: AsyncSession) -> None:
    user = await create_user(db_session)
    tokens = await create_auth_session(db_session, user)

    current = await get_current_auth(db_session, _bearer(tokens.access_token))

    assert current.user.id == user.id
    assert current.session_id is not None


async def test_inactive_user_is_rejected(db_session: AsyncSession) -> None:
    user = await create_user(db_session, is_active=False)
    tokens = await create_auth_session(db_session, user)

    with pytest.raises(HTTPException) as exc:
        await get_current_auth(db_session, _bearer(tokens.access_token))

    assert exc.value.status_code == 401


@pytest.mark.parametrize(
    "token", [None, "not-a-jwt", "a.b.c"], ids=["missing", "garbage", "malformed"]
)
async def test_invalid_credentials_are_rejected(
    db_session: AsyncSession, token: str | None
) -> None:
    credentials = None if token is None else _bearer(token)

    with pytest.raises(HTTPException) as exc:
        await get_current_auth(db_session, credentials)

    assert exc.value.status_code == 401
    assert exc.value.headers == {"WWW-Authenticate": "Bearer"}


async def test_token_for_deleted_user_is_rejected(db_session: AsyncSession) -> None:
    token = create_access_token(uuid.uuid4(), uuid.uuid4())

    with pytest.raises(HTTPException) as exc:
        await get_current_auth(db_session, _bearer(token))

    assert exc.value.status_code == 401


async def test_revoked_session_is_rejected(db_session: AsyncSession) -> None:
    user = await create_user(db_session)
    tokens = await create_auth_session(db_session, user)

    result = await db_session.execute(
        select(RefreshSession).where(
            RefreshSession.user_id == user.id,
        )
    )
    refresh_session = result.scalar_one()

    refresh_session.revoked_at = datetime.now(UTC)
    await db_session.commit()

    with pytest.raises(HTTPException) as exc:
        await get_current_auth(db_session, _bearer(tokens.access_token))

    assert exc.value.status_code == 401


async def test_me_returns_current_user(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)
    tokens = await create_auth_session(db_session, user)

    response = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {tokens.access_token}"},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["id"] == str(user.id)
    assert body["email"] == user.email
    assert body["username"] == user.username
    assert body["is_active"] is True


async def test_me_without_token_returns_401(client: AsyncClient) -> None:
    response = await client.get("/api/v1/auth/me")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"

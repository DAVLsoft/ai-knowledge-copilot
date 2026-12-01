import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from httpx import AsyncClient
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.core.config import settings
from app.core.errors import UnauthorizedError
from app.core.security import (
    create_refresh_token,
    decode_access_token,
    hash_refresh_token,
)
from app.models.refresh_session import RefreshSession
from app.models.user import User
from app.services.auth import (
    AuthTokenPair,
    create_auth_session,
    refresh_auth_session,
    revoke_auth_session,
)
from tests.integration.factories import PASSWORD, create_user


class _DriverUniqueError(Exception):
    def __init__(self, sqlstate: str | None, constraint_name: str | None) -> None:
        super().__init__("db error")
        self.sqlstate = sqlstate
        self.constraint_name = constraint_name


def _make_integrity_error(
    *, sqlstate: str | None, constraint: str | None, nested: bool = False
) -> IntegrityError:
    inner = _DriverUniqueError(sqlstate, constraint)
    if nested:
        orig = Exception("driver wrapper")
        orig.__cause__ = inner
    else:
        orig = inner
    return IntegrityError("INSERT INTO users ...", params=None, orig=orig)


async def test_register_creates_user(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/register",
        json={
            "email": "New.User@Example.com",
            "username": "newuser",
            "password": PASSWORD,
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["email"] == "new.user@example.com"
    assert body["username"] == "newuser"
    assert body["is_active"] is True
    assert "password" not in body
    assert "hashed_password" not in body


@pytest.mark.parametrize(
    "second_payload",
    [
        {"email": "dup@example.com", "username": "another", "password": PASSWORD},
        {"email": "another@example.com", "username": "duplicate", "password": PASSWORD},
    ],
    ids=["duplicate-email", "duplicate-username"],
)
async def test_register_duplicate_identity_returns_409(
    client: AsyncClient,
    second_payload: dict[str, str],
) -> None:
    payload = {
        "email": "dup@example.com",
        "username": "duplicate",
        "password": PASSWORD,
    }
    assert (await client.post("/api/v1/register", json=payload)).status_code == 201

    response = await client.post("/api/v1/register", json=second_payload)

    assert response.status_code == 409
    assert response.json() == {"detail": "Username or email already registered"}


async def test_register_handles_commit_integrity_race_and_reraises_other_errors(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = RegisterRequest(
        email="race@example.com",
        username="raceuser",
        password=SecretStr(PASSWORD),
    )

    assert response.status_code == 200

    body = response.json()

    assert body["token_type"] == "bearer"  # noqa: S105 -- OAuth token type.
    assert body["access_token"]
    assert body["refresh_token"]
    assert body["expires_in"] == settings.jwt_access_token_expire_minutes * 60

    payload = decode_access_token(body["access_token"])

    assert payload.user_id == user.id
    assert payload.session_id is not None

    result = await db_session.execute(
        select(RefreshSession).where(
            RefreshSession.session_id == payload.session_id,
            RefreshSession.user_id == user.id,
        )
    )
    refresh_session = result.scalar_one()

    assert refresh_session.token_hash == hash_refresh_token(body["refresh_token"])
    assert refresh_session.consumed_at is None
    assert refresh_session.revoked_at is None
    assert refresh_session.expires_at is not None

    profile = body["user"]

    assert profile["id"] == str(user.id)
    assert profile["email"] == user.email
    assert profile["username"] == user.username
    assert profile["full_name"] == user.full_name
    assert "hashed_password" not in profile


async def test_login_returns_null_full_name_for_new_user(client: AsyncClient) -> None:
    username = "newprofile"
    register = await client.post(
        "/api/v1/register",
        json={"email": "newprofile@example.com", "username": username, "password": PASSWORD},
    )
    with pytest.raises(UserAlreadyExistsError):
        await auth_service.register_user(db_session, request)

    monkeypatch.setattr(
        db_session,
        "commit",
        AsyncMock(
            side_effect=_make_integrity_error(sqlstate="23503", constraint="fk_workspaces_owner")
        ),
    )
    with pytest.raises(IntegrityError):
        await auth_service.register_user(db_session, request)


async def test_login_returns_working_token_for_email_and_username(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)

    for identifier in (user.email, f"  {user.username.upper()}  "):
        response = await client.post(
            "/api/v1/login",
            data={"username": identifier, "password": PASSWORD},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["token_type"] == "bearer"  # noqa: S105
        assert decode_access_token(body["access_token"]) == user.id


@pytest.mark.parametrize(
    ("identifier", "password", "is_active"),
    [
        ("user@example.com", "wrong-password", True),
        ("missing@example.com", PASSWORD, True),
        ("missinguser", PASSWORD, True),
        ("user@example.com", PASSWORD, False),
        ("testuser", PASSWORD, False),
    ],
    ids=[
        "wrong-password",
        "unknown-email",
        "unknown-username",
        "inactive-email",
        "inactive-username",
    ],
)
async def test_login_rejects_bad_credentials(
    client: AsyncClient,
    db_session: AsyncSession,
    identifier: str,
    password: str,
    is_active: bool,
) -> None:
    await create_user(db_session, is_active=is_active)

    response = await client.post(
        "/api/v1/login",
        data={"username": identifier, "password": password},
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


async def test_refresh_rotates_tokens(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)

    login_response = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )

    assert login_response.status_code == 200

    old_tokens = login_response.json()
    old_refresh_token = old_tokens["refresh_token"]

    old_payload = decode_access_token(old_tokens["access_token"])

    refresh_response = await client.post(
        "/api/v1/refresh",
        json={"refresh_token": old_refresh_token},
    )

    assert refresh_response.status_code == 200

    new_tokens = refresh_response.json()

    assert new_tokens["access_token"]
    assert new_tokens["refresh_token"]
    assert new_tokens["refresh_token"] != old_refresh_token
    assert new_tokens["token_type"] == "bearer"  # noqa: S105 -- OAuth token type.
    assert new_tokens["expires_in"] == old_tokens["expires_in"]

    new_payload = decode_access_token(new_tokens["access_token"])

    assert new_payload.user_id == user.id
    assert new_payload.session_id == old_payload.session_id

    result = await db_session.execute(
        select(RefreshSession).where(
            RefreshSession.token_hash == hash_refresh_token(old_refresh_token)
        )
    )
    old_session = result.scalar_one()

    assert old_session.consumed_at is not None
    assert old_session.revoked_at is None
    assert old_session.replaced_by_token_id is not None

    result = await db_session.execute(
        select(RefreshSession).where(RefreshSession.id == old_session.replaced_by_token_id)
    )
    new_session = result.scalar_one()

    assert new_session.session_id == old_session.session_id
    assert new_session.user_id == user.id
    assert new_session.token_hash == hash_refresh_token(new_tokens["refresh_token"])
    assert new_session.consumed_at is None
    assert new_session.revoked_at is None


async def test_reusing_old_refresh_token_revokes_session(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)

    login_response = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )

    assert login_response.status_code == 200

    old_refresh_token = login_response.json()["refresh_token"]

    first_refresh = await client.post(
        "/api/v1/refresh",
        json={"refresh_token": old_refresh_token},
    )

    assert first_refresh.status_code == 200

    new_refresh_token = first_refresh.json()["refresh_token"]

    reuse_response = await client.post(
        "/api/v1/refresh",
        json={"refresh_token": old_refresh_token},
    )

    assert reuse_response.status_code == 401
    assert reuse_response.json()["detail"] == "Refresh token reuse detected"

    result = await db_session.execute(
        select(RefreshSession).where(
            RefreshSession.user_id == user.id,
        )
    )
    sessions = list(result.scalars().all())

    assert len(sessions) == 2

    for refresh_session in sessions:
        assert refresh_session.revoked_at is not None

    assert sessions[0].consumed_at is not None
    assert sessions[1].consumed_at is None

    revoked_token_response = await client.post(
        "/api/v1/refresh",
        json={"refresh_token": new_refresh_token},
    )

    assert revoked_token_response.status_code == 401
    assert revoked_token_response.json()["detail"] == "Refresh session has been revoked"


async def test_logout_revokes_session_and_invalidates_tokens(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)

    login_response = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )

    assert login_response.status_code == 200

    tokens = login_response.json()
    access_token = tokens["access_token"]
    refresh_token = tokens["refresh_token"]

    payload = decode_access_token(access_token)

    logout_response = await client.post(
        "/api/v1/logout",
        headers={"Authorization": f"Bearer {access_token}"},
    )

    assert logout_response.status_code == 204
    assert logout_response.content == b""

    result = await db_session.execute(
        select(RefreshSession).where(
            RefreshSession.user_id == user.id,
            RefreshSession.session_id == payload.session_id,
        )
    )
    refresh_session = result.scalar_one()

    assert refresh_session.revoked_at is not None

    me_response = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )

    assert me_response.status_code == 401

    refresh_response = await client.post(
        "/api/v1/refresh",
        json={"refresh_token": refresh_token},
    )

    assert refresh_response.status_code == 401
    assert refresh_response.json()["detail"] == "Refresh session has been revoked"


async def test_refresh_and_logout_concurrently_revoke_all_tokens(
    engine: AsyncEngine,
) -> None:
    async with AsyncSession(engine, expire_on_commit=False) as setup_session:
        user = await create_user(
            setup_session,
            email="concurrent@example.com",
            username="concurrent",
        )
        tokens = await create_auth_session(setup_session, user)

    session_id = decode_access_token(tokens.access_token).session_id

    try:

        async def refresh() -> AuthTokenPair | UnauthorizedError:
            async with AsyncSession(engine, expire_on_commit=False) as session:
                try:
                    return await refresh_auth_session(
                        session,
                        tokens.refresh_token,
                    )
                except UnauthorizedError as exc:
                    return exc

        async def logout() -> None:
            async with AsyncSession(engine, expire_on_commit=False) as session:
                await revoke_auth_session(
                    session,
                    user.id,
                    session_id,
                )

        refresh_result, _ = await asyncio.gather(
            refresh(),
            logout(),
        )

        assert isinstance(refresh_result, (AuthTokenPair, UnauthorizedError))

        async with AsyncSession(engine) as verification_session:
            result = await verification_session.execute(
                select(RefreshSession).where(
                    RefreshSession.user_id == user.id,
                    RefreshSession.session_id == session_id,
                )
            )

            refresh_sessions = list(result.scalars().all())

        assert len(refresh_sessions) in {1, 2}

        for refresh_session in refresh_sessions:
            assert refresh_session.revoked_at is not None

    finally:
        async with AsyncSession(engine) as cleanup_session:
            await cleanup_session.execute(
                delete(RefreshSession).where(
                    RefreshSession.user_id == user.id,
                )
            )
            await cleanup_session.execute(delete(User).where(User.id == user.id))
            await cleanup_session.commit()


async def test_login_rate_limit(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "auth_login_rate_limit", 3)

    payload = {
        "username": "missing@example.com",
        "password": PASSWORD,
    }

    for _ in range(settings.auth_login_rate_limit):
        response = await client.post(
            "/api/v1/login",
            data=payload,
        )

        assert response.status_code == 401

    response = await client.post(
        "/api/v1/login",
        data=payload,
    )

    assert response.status_code == 429
    assert response.json() == {"detail": "Too many requests. Try again later."}


async def test_register_rate_limit(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "auth_register_rate_limit", 2)

    for index in range(settings.auth_register_rate_limit):
        response = await client.post(
            "/api/v1/register",
            json={
                "email": f"user{index}@example.com",
                "username": f"user{index}",
                "password": PASSWORD,
            },
        )

        assert response.status_code == 201

    response = await client.post(
        "/api/v1/register",
        json={
            "email": "blocked@example.com",
            "username": "blockeduser",
            "password": PASSWORD,
        },
    )

    assert response.status_code == 429
    assert response.json() == {"detail": "Too many requests. Try again later."}


async def test_login_and_register_have_separate_rate_limits(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "auth_login_rate_limit", 1)
    monkeypatch.setattr(settings, "auth_register_rate_limit", 1)

    login_payload = {
        "username": "missing@example.com",
        "password": PASSWORD,
    }

    response = await client.post(
        "/api/v1/login",
        data=login_payload,
    )

    assert response.status_code == 401

    response = await client.post(
        "/api/v1/login",
        data=login_payload,
    )

    assert response.status_code == 429

    response = await client.post(
        "/api/v1/register",
        json={
            "email": "newuser@example.com",
            "username": "newuser",
            "password": PASSWORD,
        },
    )

    assert response.status_code == 201


async def test_expired_refresh_token_is_rejected(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)
    refresh_token = create_refresh_token()
    refresh_session = RefreshSession(
        session_id=uuid.uuid4(),
        user_id=user.id,
        token_hash=hash_refresh_token(refresh_token),
        expires_at=datetime.now(UTC) - timedelta(seconds=1),
    )

    db_session.add(refresh_session)
    await db_session.commit()

    response = await client.post(
        "/api/v1/refresh",
        json={"refresh_token": refresh_token},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Refresh token has expired"

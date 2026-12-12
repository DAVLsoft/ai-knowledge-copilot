import asyncio
import logging
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

import app.services.auth as auth_service
from app.core.config import settings
from app.core.errors import UnauthorizedError, UserAlreadyExistsError
from app.core.security import (
    create_refresh_token,
    decode_access_token,
    hash_refresh_token,
)
from app.models.refresh_session import RefreshSession
from app.models.user import User
from app.models.workspace import Workspace
from app.schemas.auth import RegisterRequest
from app.services.auth import (
    AuthTokenPair,
    create_auth_session,
    refresh_auth_session,
    revoke_auth_session,
    revoke_auth_session_by_refresh_token,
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


async def test_register_creates_user(client: AsyncClient, db_session: AsyncSession) -> None:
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
    registered_user_id = uuid.UUID(body["id"])

    workspaces = await db_session.scalars(
        select(Workspace).where(Workspace.owner_id == registered_user_id)
    )

    user_workspaces = workspaces.all()

    assert len(user_workspaces) == 1

    login = await client.post("/api/v1/login", data={"username": "newuser", "password": PASSWORD})
    assert login.status_code == 200
    assert login.json()["user"] == body
    assert login.json()["user"]["full_name"] is None


async def test_register_rejects_unexpected_fields(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    email = "unexpected-field@example.com"
    response = await client.post(
        "/api/v1/register",
        json={"email": email, "username": "newuser", "password": PASSWORD, "is_active": False},
    )

    assert response.status_code == 422
    assert response.json()["details"] == [{"loc": ["body", "is_active"], "type": "extra_forbidden"}]
    assert await db_session.scalar(select(User.id).where(User.email == email)) is None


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

    monkeypatch.setattr(
        db_session,
        "commit",
        AsyncMock(
            side_effect=_make_integrity_error(
                sqlstate="23505", constraint="ix_users_username", nested=True
            )
        ),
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


@pytest.mark.parametrize("password", [PASSWORD, "\U0001f512" * 18], ids=["standard", "72-bytes"])
async def test_login_returns_working_token(
    client: AsyncClient,
    db_session: AsyncSession,
    password: str,
) -> None:
    user = await create_user(db_session, password=password)

    response = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": password},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["token_type"] == "bearer"  # noqa: S105 -- OAuth token type.
    assert body["access_token"]
    assert "refresh_token" not in body
    assert body["expires_in"] == settings.jwt_access_token_expire_minutes * 60

    refresh_token = response.cookies.get("refresh_token")
    assert refresh_token

    set_cookie_headers = response.headers.get_list("set-cookie")
    refresh_cookie_header = next(
        header for header in set_cookie_headers if header.startswith("refresh_token=")
    )

    assert "httponly" in refresh_cookie_header.lower()
    assert f"max-age={settings.refresh_cookie_max_age}" in refresh_cookie_header.lower()
    assert f"path={settings.auth_refresh_cookie_path}" in refresh_cookie_header.lower()
    assert f"samesite={settings.auth_refresh_cookie_samesite}" in refresh_cookie_header.lower()

    if settings.auth_refresh_cookie_secure:
        assert "secure" in refresh_cookie_header.lower()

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

    assert refresh_session.token_hash == hash_refresh_token(refresh_token)
    assert refresh_session.consumed_at is None
    assert refresh_session.revoked_at is None
    assert refresh_session.expires_at is not None

    profile = body["user"]

    assert profile["id"] == str(user.id)
    assert profile["email"] == user.email
    assert profile["username"] == user.username
    assert profile["full_name"] == user.full_name
    assert "hashed_password" not in profile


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


@pytest.mark.parametrize("password", ["x" * 73, "\U0001f512" * 19], ids=["ascii", "unicode"])
async def test_login_rejects_oversized_password_without_exposing_it(
    client: AsyncClient,
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
    password: str,
) -> None:
    user = await create_user(db_session)
    expected_error = {
        "detail": "Invalid request",
        "details": [{"loc": ["body", "password"], "type": "value_error"}],
    }

    with caplog.at_level(logging.DEBUG):
        for identifier in (user.email, "missing@example.com"):
            response = await client.post(
                "/api/v1/login", data={"username": identifier, "password": password}
            )

            assert response.status_code == 422
            assert response.json() == expected_error
            assert password not in response.text

    assert password not in caplog.text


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
    old_refresh_token = login_response.cookies.get("refresh_token")
    assert old_refresh_token
    assert "refresh_token" not in old_tokens

    old_payload = decode_access_token(old_tokens["access_token"])

    refresh_response = await client.post("/api/v1/refresh")

    assert refresh_response.status_code == 200

    new_tokens = refresh_response.json()
    new_refresh_token = refresh_response.cookies.get("refresh_token")

    assert new_tokens["access_token"]
    assert new_refresh_token
    assert new_refresh_token != old_refresh_token
    assert "refresh_token" not in new_tokens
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
    assert new_session.token_hash == hash_refresh_token(new_refresh_token)
    assert new_session.consumed_at is None
    assert new_session.revoked_at is None


async def test_refresh_rejects_inactive_user_without_rotating_token(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)
    tokens = await create_auth_session(db_session, user)

    user.is_active = False
    await db_session.commit()

    response = await client.post(
        "/api/v1/refresh",
        headers={"Cookie": f"refresh_token={tokens.refresh_token}"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid refresh token"

    refresh_session = await db_session.scalar(
        select(RefreshSession).where(
            RefreshSession.token_hash == hash_refresh_token(tokens.refresh_token)
        )
    )

    assert refresh_session is not None
    assert refresh_session.consumed_at is None
    assert refresh_session.replaced_by_token_id is None
    assert refresh_session.revoked_at is None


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

    old_refresh_token = login_response.cookies.get("refresh_token")
    assert old_refresh_token

    first_refresh = await client.post("/api/v1/refresh")

    assert first_refresh.status_code == 200

    new_refresh_token = first_refresh.cookies.get("refresh_token")
    assert new_refresh_token
    assert new_refresh_token != old_refresh_token

    reuse_response = await client.post(
        "/api/v1/refresh",
        headers={"Cookie": f"refresh_token={old_refresh_token}"},
    )

    assert reuse_response.request.headers["cookie"] == (f"refresh_token={old_refresh_token}")

    assert reuse_response.status_code == 401
    assert reuse_response.json()["detail"] == "Refresh token reuse detected"

    result = await db_session.execute(
        select(RefreshSession).where(
            RefreshSession.user_id == user.id,
        )
    )
    sessions = list(result.scalars().all())

    assert len(sessions) == 2

    old_session = next(
        session
        for session in sessions
        if session.token_hash == hash_refresh_token(old_refresh_token)
    )
    new_session = next(
        session
        for session in sessions
        if session.token_hash == hash_refresh_token(new_refresh_token)
    )

    assert old_session.revoked_at is not None
    assert old_session.consumed_at is not None

    assert new_session.revoked_at is not None
    assert new_session.consumed_at is None

    client.cookies.set(
        "refresh_token",
        new_refresh_token,
        domain="test",
        path=settings.auth_refresh_cookie_path,
    )

    revoked_token_response = await client.post(
        "/api/v1/refresh",
        headers={"Cookie": f"refresh_token={new_refresh_token}"},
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
    refresh_token = login_response.cookies.get("refresh_token")
    assert refresh_token

    payload = decode_access_token(access_token)

    logout_response = await client.post(
        "/api/v1/logout",
        headers={"Cookie": f"refresh_token={refresh_token}"},
    )

    assert logout_response.status_code == 204
    assert logout_response.content == b""
    assert "authorization" not in logout_response.request.headers
    assert logout_response.request.headers["cookie"] == (f"refresh_token={refresh_token}")

    set_cookie_headers = logout_response.headers.get_list("set-cookie")
    deletion_cookie = next(
        header for header in set_cookie_headers if header.startswith("refresh_token=")
    )

    assert "max-age=0" in deletion_cookie.lower()
    assert "httponly" in deletion_cookie.lower()
    assert f"path={settings.auth_refresh_cookie_path}" in deletion_cookie.lower()
    assert f"samesite={settings.auth_refresh_cookie_samesite}" in deletion_cookie.lower()

    if settings.auth_refresh_cookie_secure:
        assert "secure" in deletion_cookie.lower()

    assert client.cookies.get("refresh_token") is None

    result = await db_session.execute(
        select(RefreshSession).where(
            RefreshSession.user_id == user.id,
            RefreshSession.session_id == payload.session_id,
        )
    )
    refresh_sessions = list(result.scalars().all())

    assert refresh_sessions
    assert all(session.revoked_at is not None for session in refresh_sessions)

    me_response = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )

    assert me_response.status_code == 401

    refresh_response = await client.post(
        "/api/v1/refresh",
        headers={"Cookie": f"refresh_token={refresh_token}"},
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
                await revoke_auth_session_by_refresh_token(
                    session,
                    tokens.refresh_token,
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


async def test_login_and_register_rate_limits_are_enforced_independently(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "auth_login_rate_limit", 2)
    monkeypatch.setattr(settings, "auth_register_rate_limit", 2)
    too_many = {"detail": "Too many requests. Try again later."}

    login = {"username": "missing@example.com", "password": PASSWORD}
    for _ in range(2):
        assert (await client.post("/api/v1/login", data=login)).status_code == 401
    blocked = await client.post("/api/v1/login", data=login)
    assert blocked.status_code == 429
    assert blocked.json() == too_many

    for index in range(3):
        response = await client.post(
            "/api/v1/register",
            json={
                "email": f"user{index}@example.com",
                "username": f"user{index}",
                "password": PASSWORD,
            },
        )
        if index < 2:
            assert response.status_code == 201
    assert response.status_code == 429
    assert response.json() == too_many


@pytest.mark.parametrize("case", ["unknown", "expired"])
async def test_refresh_rejects_unknown_and_expired_tokens(
    client: AsyncClient,
    db_session: AsyncSession,
    case: str,
) -> None:
    refresh_token = create_refresh_token()

    if case == "expired":
        user = await create_user(db_session)
        db_session.add(
            RefreshSession(
                session_id=uuid.uuid4(),
                user_id=user.id,
                token_hash=hash_refresh_token(refresh_token),
                expires_at=datetime.now(UTC) - timedelta(seconds=1),
            )
        )
        await db_session.commit()

    response = await client.post(
        "/api/v1/refresh",
        headers={"Cookie": f"refresh_token={refresh_token}"},
    )

    assert response.status_code == 401
    assert (
        response.json()["detail"]
        == {
            "unknown": "Invalid refresh token",
            "expired": "Refresh token has expired",
        }[case]
    )


async def test_refresh_rate_limit_blocks_rotation(
    client: AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "auth_refresh_rate_limit", 2)
    user = await create_user(db_session)
    tokens = await create_auth_session(db_session, user)

    assert (await client.post("/api/v1/refresh")).status_code == 401
    refreshed = await client.post(
        "/api/v1/refresh", headers={"Cookie": f"refresh_token={tokens.refresh_token}"}
    )
    assert refreshed.status_code == 200
    replacement = refreshed.cookies["refresh_token"]

    blocked = await client.post(
        "/api/v1/refresh", headers={"Cookie": f"refresh_token={replacement}"}
    )
    assert blocked.status_code == 429
    assert blocked.json() == {"detail": "Too many requests. Try again later."}
    assert "set-cookie" not in blocked.headers

    stored = await db_session.scalar(
        select(RefreshSession).where(RefreshSession.token_hash == hash_refresh_token(replacement))
    )
    assert stored is not None
    assert stored.consumed_at is None


async def test_refresh_rejects_missing_cookie(
    client: AsyncClient,
) -> None:
    response = await client.post("/api/v1/refresh")

    assert response.status_code == 401
    assert "www-authenticate" not in response.headers
    assert response.json()["detail"] == "Refresh token is missing"


async def test_refresh_rejects_invalid_cookie(
    client: AsyncClient,
) -> None:
    response = await client.post(
        "/api/v1/refresh",
        headers={"Cookie": "refresh_token=invalid-token"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid refresh token"


@pytest.mark.parametrize("operation", ["create", "refresh", "revoke"])
async def test_session_operations_rollback_and_reraise_on_commit_failure(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    user = await create_user(db_session)
    tokens = await create_auth_session(db_session, user)
    session_id = decode_access_token(tokens.access_token).session_id

    async def run_operation() -> None:
        if operation == "create":
            await create_auth_session(db_session, user)
        elif operation == "refresh":
            await refresh_auth_session(db_session, tokens.refresh_token)
        else:
            await revoke_auth_session(db_session, user.id, session_id)

    rollback = AsyncMock()
    monkeypatch.setattr(db_session, "commit", AsyncMock(side_effect=RuntimeError("boom")))
    monkeypatch.setattr(db_session, "rollback", rollback)

    with pytest.raises(RuntimeError, match="boom"):
        await run_operation()

    rollback.assert_awaited_once()


async def test_logout_rejects_missing_cookie(
    client: AsyncClient,
) -> None:
    response = await client.post("/api/v1/logout")

    assert response.status_code == 401
    assert "www-authenticate" not in response.headers
    assert response.json()["detail"] == "Refresh token is missing"


@pytest.mark.parametrize(
    "case",
    ["unknown", "expired", "revoked"],
    ids=["unknown-token", "expired-token", "revoked-token"],
)
async def test_logout_clears_cookie_for_unusable_refresh_token(
    client: AsyncClient,
    db_session: AsyncSession,
    case: str,
) -> None:
    refresh_token = create_refresh_token()

    if case != "unknown":
        user = await create_user(db_session)
        tokens = await create_auth_session(db_session, user)
        refresh_token = tokens.refresh_token

        refresh_session = await db_session.scalar(
            select(RefreshSession).where(
                RefreshSession.token_hash == hash_refresh_token(refresh_token)
            )
        )
        assert refresh_session is not None

        if case == "expired":
            refresh_session.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        else:
            refresh_session.revoked_at = datetime.now(UTC)

        await db_session.commit()

    response = await client.post(
        "/api/v1/logout",
        headers={"Cookie": f"refresh_token={refresh_token}"},
    )

    expected_status = 401 if case == "unknown" else 204
    assert response.status_code == expected_status

    if case == "unknown":
        assert response.json() == {"detail": "Invalid refresh token"}

    deletion_cookie = next(
        header
        for header in response.headers.get_list("set-cookie")
        if header.startswith("refresh_token=")
    )

    assert "max-age=0" in deletion_cookie.lower()
    assert f"path={settings.auth_refresh_cookie_path}" in deletion_cookie.lower()
    assert "httponly" in deletion_cookie.lower()

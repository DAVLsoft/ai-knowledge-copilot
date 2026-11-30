from unittest.mock import AsyncMock

import pytest
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

import app.services.auth as auth_service
from app.core.errors import UserAlreadyExistsError
from app.core.security import decode_access_token
from app.schemas.auth import RegisterRequest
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

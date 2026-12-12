import uuid
from datetime import datetime

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.auth import create_auth_session
from tests.integration.factories import create_user


async def test_list_users_paginates(client: AsyncClient, db_session: AsyncSession) -> None:
    users = []
    for i in range(3):
        users.append(
            await create_user(
                db_session,
                email=f"u{i}@example.com",
                username=f"user{i}",
            )
        )

    tokens = await create_auth_session(db_session, users[0])
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    everyone = await client.get("/api/v1/users", headers=headers)
    page = await client.get(
        "/api/v1/users",
        params={"limit": 2, "offset": 1},
        headers=headers,
    )

    assert everyone.status_code == 200
    assert len(everyone.json()) == 3
    assert [u["id"] for u in page.json()] == [u["id"] for u in everyone.json()][1:3]
    assert "hashed_password" not in everyone.json()[0]


async def test_list_users_validates_query(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)
    tokens = await create_auth_session(db_session, user)

    response = await client.get(
        "/api/v1/users",
        params={"limit": 0},
        headers={"Authorization": f"Bearer {tokens.access_token}"},
    )
    assert response.status_code == 422


async def test_get_user(client: AsyncClient, db_session: AsyncSession) -> None:
    user = await create_user(db_session)
    current_user = await create_user(
        db_session,
        email="current@example.com",
        username="current",
    )
    tokens = await create_auth_session(db_session, current_user)

    response = await client.get(
        f"/api/v1/users/{user.id}",
        headers={"Authorization": f"Bearer {tokens.access_token}"},
    )

    assert response.status_code == 200
    assert response.json()["email"] == user.email


async def test_get_unknown_user_returns_404(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)
    tokens = await create_auth_session(db_session, user)

    response = await client.get(
        f"/api/v1/users/{uuid.uuid4()}",
        headers={"Authorization": f"Bearer {tokens.access_token}"},
    )
    assert response.status_code == 404
    assert response.json() == {"detail": "User not found"}


async def test_get_me_returns_current_user(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    other_user = await create_user(db_session)
    user = await create_user(db_session, email="current@example.com", username="current")
    tokens = await create_auth_session(db_session, user)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.get("/api/v1/users/me", headers=headers)

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == str(user.id)
    assert body["email"] == user.email
    assert body["username"] == user.username
    assert body["full_name"] == user.full_name
    assert body["is_active"] is True
    assert datetime.fromisoformat(body["created_at"]) == user.created_at
    assert datetime.fromisoformat(body["updated_at"]) == user.updated_at
    assert "hashed_password" not in body

    by_id = await client.get(f"/api/v1/users/{other_user.id}", headers=headers)
    assert by_id.status_code == 200
    assert by_id.json()["id"] == str(other_user.id)


@pytest.mark.parametrize(
    ("endpoint", "token"),
    [
        ("list", None),
        ("list", "not-a-jwt"),
        ("detail", None),
        ("detail", "not-a-jwt"),
    ],
    ids=[
        "list-missing-token",
        "list-invalid-token",
        "detail-missing-token",
        "detail-invalid-token",
    ],
)
async def test_user_endpoints_reject_unauthenticated_access(
    client: AsyncClient,
    endpoint: str,
    token: str | None,
) -> None:
    path = "/api/v1/users" if endpoint == "list" else f"/api/v1/users/{uuid.uuid4()}"
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}

    response = await client.get(path, headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("token", [None, "not-a-jwt"], ids=["missing", "invalid"])
async def test_get_me_rejects_missing_or_invalid_token(
    client: AsyncClient,
    token: str | None,
) -> None:
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}

    response = await client.get("/api/v1/users/me", headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"

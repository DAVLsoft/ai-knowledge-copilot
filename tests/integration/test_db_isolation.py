from collections.abc import AsyncIterator

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_session
from app.main import app
from app.models.user import User

PAYLOAD = {
    "email": "iso@example.com",
    "username": "iso",
    "password": "S3cure-pass-123",
}


async def test_readiness_uses_test_db(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health/db")
    assert response.status_code == 200


async def test_commit_is_visible_within_test(client: AsyncClient, db_session: AsyncSession) -> None:
    response = await client.post("/api/v1/register", json=PAYLOAD)
    assert response.status_code == 201
    users = (await db_session.scalars(select(User))).all()
    assert [u.email for u in users] == [PAYLOAD["email"]]


async def test_previous_test_data_was_rolled_back(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    assert (await db_session.scalars(select(User))).all() == []
    response = await client.post("/api/v1/register", json=PAYLOAD)
    assert response.status_code == 201


class _UnavailableSession:
    async def execute(self, *_: object) -> None:
        raise OSError("Database connection refused")


async def test_readiness_returns_503_when_database_unavailable(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _get_session() -> AsyncIterator[_UnavailableSession]:
        yield _UnavailableSession()

    monkeypatch.setitem(
        app.dependency_overrides,
        get_session,
        _get_session,
    )

    response = await client.get("/api/v1/health/db")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database unavailable"}

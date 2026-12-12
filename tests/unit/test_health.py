from collections.abc import AsyncIterator

import pytest
from httpx import AsyncClient
from sqlalchemy.exc import SQLAlchemyError

from app.db.session import get_session
from app.main import app


async def test_liveness(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


class _Session:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    async def execute(self, *_: object) -> None:
        if self.error:
            raise self.error


def _use_session(
    session: _Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _get_session() -> AsyncIterator[_Session]:
        yield session

    monkeypatch.setitem(app.dependency_overrides, get_session, _get_session)


async def test_readiness_ok(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_session(_Session(), monkeypatch)

    response = await client.get("/api/v1/health/db")

    assert response.status_code == 200


@pytest.mark.parametrize(
    "error",
    [
        SQLAlchemyError("Database error"),
        OSError("Connection refused"),
        TimeoutError("Database query timed out"),
    ],
)
async def test_readiness_returns_503_when_db_unavailable(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    _use_session(_Session(error), monkeypatch)

    response = await client.get("/api/v1/health/db")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database unavailable"}

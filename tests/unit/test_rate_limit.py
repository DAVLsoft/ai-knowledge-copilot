
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import RateLimitExceededError
from app.services.rate_limit import enforce_rate_limit


def make_session(request_count: int = 1) -> MagicMock:
    session = MagicMock()
    result = MagicMock()
    result.one.return_value = MagicMock(request_count=request_count)

    session.execute = AsyncMock(return_value=result)
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    return session


@pytest.mark.parametrize("request_count", [1, 2, 5])
async def test_enforce_rate_limit_success(request_count: int) -> None:
    session = make_session(request_count)

    await enforce_rate_limit(
        session=cast(AsyncSession, session),
        key="login:192.168.1.10",
        limit=5,
        window_seconds=60,
    )

    session.execute.assert_awaited_once()
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()


async def test_enforce_rate_limit_exceeded() -> None:
    session = make_session(request_count=6)

    with pytest.raises(RateLimitExceededError):
        await enforce_rate_limit(
            session=cast(AsyncSession, session),
            key="login:192.168.1.10",
            limit=5,
            window_seconds=60,
        )

    session.execute.assert_awaited_once()
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()


async def test_enforce_rate_limit_execute_error() -> None:
    session = make_session()
    session.execute.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await enforce_rate_limit(
            session=cast(AsyncSession, session),
            key="login:192.168.1.10",
            limit=5,
            window_seconds=60,
        )

    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


async def test_enforce_rate_limit_commit_error() -> None:
    session = make_session()
    session.commit.side_effect = RuntimeError("Commit failed")

    with pytest.raises(RuntimeError, match="Commit failed"):
        await enforce_rate_limit(
            session=cast(AsyncSession, session),
            key="login:192.168.1.10",
            limit=5,
            window_seconds=60,
        )

    session.rollback.assert_awaited_once()

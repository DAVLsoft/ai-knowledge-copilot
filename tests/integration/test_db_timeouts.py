from time import monotonic

import pytest
from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError
from sqlalchemy.ext.asyncio import create_async_engine


async def test_pool_timeout(test_database_url: URL) -> None:
    engine = create_async_engine(
        test_database_url,
        pool_size=1,
        max_overflow=0,
        pool_timeout=0.2,
    )

    try:
        async with engine.connect():
            with pytest.raises(SQLAlchemyTimeoutError):
                async with engine.connect():
                    pass
    finally:
        await engine.dispose()


async def test_query_timeout(test_database_url: URL) -> None:
    engine = create_async_engine(
        test_database_url,
        connect_args={"command_timeout": 0.2},
    )

    try:
        async with engine.connect() as connection:
            with pytest.raises(TimeoutError):
                await connection.execute(text("SELECT pg_sleep(2)"))
    finally:
        await engine.dispose()


async def test_connection_timeout_is_bounded(test_database_url: URL) -> None:
    unreachable_url = test_database_url.set(host="192.0.2.1")

    engine = create_async_engine(
        unreachable_url,
        connect_args={"timeout": 0.2},
    )

    started_at = monotonic()

    try:
        with pytest.raises((OSError, TimeoutError)):
            async with engine.connect():
                pass

        assert monotonic() - started_at < 2.0
    finally:
        await engine.dispose()

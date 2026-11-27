
from datetime import UTC, datetime, timedelta

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import case

from app.core.errors import RateLimitExceededError
from app.models.auth_rate_limit import AuthRateLimit


async def enforce_rate_limit(
    session: AsyncSession,
    *,
    key: str,
    limit: int,
    window_seconds: int,
) -> None:
    now = datetime.now(UTC)
    window_expired_before = now - timedelta(seconds=window_seconds)

    statement = (
        insert(AuthRateLimit)
        .values(
            key=key,
            window_started_at=now,
            request_count=1,
        )
        .on_conflict_do_update(
            index_elements=[AuthRateLimit.key],
            set_={
                "window_started_at": case(
                    (AuthRateLimit.window_started_at <= window_expired_before, now),
                    else_=AuthRateLimit.window_started_at,
                ),
                "request_count": case(
                    (AuthRateLimit.window_started_at <= window_expired_before, 1),
                    else_=AuthRateLimit.request_count + 1,
                ),
            },
        )
        .returning(
            AuthRateLimit.request_count,
            AuthRateLimit.window_started_at,
        )
    )

    try:
        result = await session.execute(statement)
        rate_limit = result.one()
        await session.commit()
    except Exception:
        await session.rollback()
        raise

    if rate_limit.request_count > limit:
        raise RateLimitExceededError("Too many requests. Try again later.")

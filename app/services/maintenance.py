import asyncio
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, or_
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.session import SessionLocal
from app.models.auth_rate_limit import AuthRateLimit
from app.models.refresh_session import RefreshSession


async def cleanup_expired_records(session: AsyncSession) -> None:
    now = datetime.now(UTC)
    longest_window = max(
        settings.auth_rate_limit_window_seconds,
        settings.document_rate_limit_window_seconds,
    )
    stale_before = now - timedelta(seconds=longest_window)

    await session.execute(
        delete(AuthRateLimit).where(AuthRateLimit.window_started_at <= stale_before)
    )
    await session.execute(
        delete(RefreshSession).where(
            or_(
                RefreshSession.expires_at <= now,
                RefreshSession.revoked_at.is_not(None),
            )
        )
    )


async def main() -> None:
    async with SessionLocal() as session, session.begin():
        await cleanup_expired_records(session)


if __name__ == "__main__":
    asyncio.run(main())

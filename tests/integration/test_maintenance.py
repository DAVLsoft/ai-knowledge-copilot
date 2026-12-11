from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.security import create_refresh_token, hash_refresh_token
from app.models.auth_rate_limit import AuthRateLimit
from app.models.refresh_session import RefreshSession
from app.services.maintenance import cleanup_expired_records
from tests.integration.factories import create_user


async def test_cleanup_preserves_active_refresh_tokens_and_rate_limits(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "auth_rate_limit_window_seconds", 60)
    monkeypatch.setattr(settings, "document_rate_limit_window_seconds", 120)
    now = datetime.now(UTC)
    user = await create_user(db_session)
    family = uuid4()
    active, consumed, expired, revoked = [
        RefreshSession(
            session_id=family,
            user_id=user.id,
            token_hash=hash_refresh_token(create_refresh_token()),
            expires_at=now + timedelta(minutes=minutes),
        )
        for minutes in (5, 5, -5, 5)
    ]
    consumed.consumed_at = now
    revoked.revoked_at = now
    db_session.add_all(
        [
            active,
            consumed,
            expired,
            revoked,
            AuthRateLimit(key="login:recent", window_started_at=now - timedelta(seconds=5)),
            AuthRateLimit(key="upload:recent", window_started_at=now - timedelta(seconds=90)),
            AuthRateLimit(key="retry:stale", window_started_at=now - timedelta(seconds=180)),
        ]
    )
    await db_session.commit()

    for _ in range(2):
        await cleanup_expired_records(db_session)
        await db_session.commit()
        sessions = await db_session.scalars(
            select(RefreshSession.id).where(RefreshSession.user_id == user.id)
        )
        counters = await db_session.scalars(select(AuthRateLimit.key))
        assert set(sessions) == {active.id, consumed.id}
        assert set(counters) == {"login:recent", "upload:recent"}

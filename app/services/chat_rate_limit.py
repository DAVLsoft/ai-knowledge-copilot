from datetime import UTC, datetime, timedelta
from math import ceil
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ChatRateLimitExceededError, UnauthorizedError
from app.models.chat_query_event import ChatQueryEvent
from app.models.user import User

CHAT_QUERY_WINDOW = timedelta(minutes=1)


async def enforce_chat_rate_limit(session: AsyncSession, *, user_id: UUID) -> None:
    try:
        # Serialize checks for this user and release the lock before invoking AI.
        locked_user = await session.scalar(
            select(User.id).where(User.id == user_id).with_for_update()
        )
        if locked_user is None:
            raise UnauthorizedError("User not found")

        now = datetime.now(UTC)
        await session.execute(
            delete(ChatQueryEvent).where(
                ChatQueryEvent.user_id == user_id,
                ChatQueryEvent.requested_at <= now - CHAT_QUERY_WINDOW,
            )
        )
        limiting_request = await session.scalar(
            select(ChatQueryEvent.requested_at)
            .where(ChatQueryEvent.user_id == user_id)
            .order_by(ChatQueryEvent.requested_at.desc())
            .offset(settings.chat_rate_limit_per_minute - 1)
            .limit(1)
        )
        if limiting_request is None:
            session.add(ChatQueryEvent(user_id=user_id, requested_at=now))
        await session.commit()
    except Exception:
        await session.rollback()
        raise

    if limiting_request is not None:
        retry_after = ceil((limiting_request + CHAT_QUERY_WINDOW - now).total_seconds())
        raise ChatRateLimitExceededError(retry_after)

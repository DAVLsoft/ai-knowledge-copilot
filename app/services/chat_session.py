from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ChatQuotaExceededError, NotFoundError
from app.models.chat_session import ChatSession
from app.models.workspace import Workspace

DEFAULT_CHAT_TITLE = "New chat"
GENERATED_TITLE_MAX_LENGTH = 60


def derive_chat_title(prompt: str, *, max_length: int = GENERATED_TITLE_MAX_LENGTH) -> str:
    title = " ".join(prompt.split())
    if not title:
        return DEFAULT_CHAT_TITLE
    if len(title) <= max_length:
        return title
    return title[: max_length - 1].rstrip() + "…"


async def create_chat_session(
    session: AsyncSession,
    *,
    workspace_id: UUID,
    user_id: UUID,
    title: str | None = None,
) -> ChatSession:
    try:
        await session.execute(
            select(Workspace.id).where(Workspace.id == workspace_id).with_for_update()
        )
        chat_count = (
            await session.scalar(
                select(func.count())
                .select_from(ChatSession)
                .where(ChatSession.workspace_id == workspace_id, ChatSession.user_id == user_id)
            )
            or 0
        )
        if chat_count >= settings.max_chats_per_workspace:
            raise ChatQuotaExceededError("Chat limit reached for this workspace")

        chat_session = ChatSession(
            workspace_id=workspace_id,
            user_id=user_id,
            title=title if title is not None else DEFAULT_CHAT_TITLE,
        )
        session.add(chat_session)
        await session.commit()
    except Exception:
        await session.rollback()
        raise

    await session.refresh(chat_session)

    return chat_session


async def list_chat_sessions(
    session: AsyncSession,
    *,
    workspace_id: UUID,
    user_id: UUID,
) -> Sequence[ChatSession]:
    result = await session.scalars(
        select(ChatSession)
        .where(ChatSession.workspace_id == workspace_id, ChatSession.user_id == user_id)
        .order_by(ChatSession.updated_at.desc(), ChatSession.id.desc())
    )
    return result.all()


async def get_owned_chat_session(
    session: AsyncSession, *, chat_id: UUID, user_id: UUID, for_update: bool = False
) -> ChatSession:
    query = (
        select(ChatSession)
        .join(Workspace, Workspace.id == ChatSession.workspace_id)
        .where(
            ChatSession.id == chat_id, ChatSession.user_id == user_id, Workspace.owner_id == user_id
        )
    )
    if for_update:
        query = query.with_for_update(of=ChatSession).execution_options(populate_existing=True)
    chat = await session.scalar(query)
    if chat is None:
        raise NotFoundError("Chat session not found")
    return chat


async def update_chat_session_title(
    session: AsyncSession,
    *,
    chat_id: UUID,
    user_id: UUID,
    title: str,
) -> ChatSession:
    chat_session = await get_owned_chat_session(
        session, chat_id=chat_id, user_id=user_id, for_update=True
    )

    chat_session.title = title
    await session.commit()
    await session.refresh(chat_session)

    return chat_session


async def delete_chat_session(
    session: AsyncSession,
    *,
    chat_id: UUID,
    user_id: UUID,
) -> None:
    chat_session = await get_owned_chat_session(
        session, chat_id=chat_id, user_id=user_id, for_update=True
    )

    await session.delete(chat_session)
    await session.commit()

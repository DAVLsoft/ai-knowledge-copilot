from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chat_message import ChatMessageRole, WorkspaceChatMessage
from app.services.ai import WorkspaceAnswer
from app.services.chat_session import get_owned_chat_session


async def list_messages(
    session: AsyncSession, *, workspace_id: UUID, offset: int = 0, limit: int = 50
) -> Sequence[WorkspaceChatMessage]:
    result = await session.scalars(
        select(WorkspaceChatMessage)
        .where(WorkspaceChatMessage.workspace_id == workspace_id)
        .order_by(WorkspaceChatMessage.id)
        .offset(offset)
        .limit(limit)
    )
    return result.all()


async def list_recent_messages(
    session: AsyncSession, *, chat_id: UUID
) -> Sequence[WorkspaceChatMessage]:
    result = await session.scalars(
        select(WorkspaceChatMessage)
        .where(WorkspaceChatMessage.chat_id == chat_id)
        .order_by(WorkspaceChatMessage.id.desc())
        .limit(50)
    )
    return list(reversed(result.all()))


async def save_turn(
    session: AsyncSession, *, chat_id: UUID, user_id: UUID, question: str, answer: WorkspaceAnswer
) -> None:
    try:
        chat = await get_owned_chat_session(
            session, chat_id=chat_id, user_id=user_id, for_update=True
        )
        chat.updated_at = datetime.now(UTC)
        session.add_all(
            [
                WorkspaceChatMessage(
                    chat_id=chat.id,
                    workspace_id=chat.workspace_id,
                    role=ChatMessageRole.USER,
                    content=question,
                    sources=[],
                ),
                WorkspaceChatMessage(
                    chat_id=chat.id,
                    workspace_id=chat.workspace_id,
                    role=ChatMessageRole.ASSISTANT,
                    content=answer.answer,
                    sources=[citation.model_dump(mode="json") for citation in answer.citations],
                ),
            ]
        )
        await session.commit()
    except SQLAlchemyError:
        await session.rollback()
        raise


async def clear_messages(session: AsyncSession, *, workspace_id: UUID) -> None:
    try:
        await session.execute(
            delete(WorkspaceChatMessage).where(WorkspaceChatMessage.workspace_id == workspace_id)
        )
        await session.commit()
    except SQLAlchemyError:
        await session.rollback()
        raise

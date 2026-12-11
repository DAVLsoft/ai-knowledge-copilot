from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ChatQuotaExceededError
from app.models.chat_message import ChatMessageRole, WorkspaceChatMessage
from app.models.chat_session import ChatSession
from app.services.ai import AIService, ChatMessage, ChatRole, WorkspaceAnswer
from app.services.chat_session import DEFAULT_CHAT_TITLE, derive_chat_title, get_owned_chat_session
from app.services.rate_limit import enforce_rate_limit

TURN_MESSAGE_COUNT = 2


async def list_messages(
    session: AsyncSession,
    *,
    workspace_id: UUID,
    chat_id: UUID | None = None,
    offset: int = 0,
    limit: int = 50,
) -> Sequence[WorkspaceChatMessage]:
    query = select(WorkspaceChatMessage).where(WorkspaceChatMessage.workspace_id == workspace_id)
    if chat_id is not None:
        query = query.where(WorkspaceChatMessage.chat_id == chat_id)

    result = await session.scalars(
        query.order_by(WorkspaceChatMessage.id).offset(offset).limit(limit)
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


async def ensure_chat_capacity(session: AsyncSession, *, chat_id: UUID) -> int:
    message_count = (
        await session.scalar(
            select(func.count())
            .select_from(WorkspaceChatMessage)
            .where(WorkspaceChatMessage.chat_id == chat_id)
        )
        or 0
    )
    if message_count + TURN_MESSAGE_COUNT > settings.chat_max_messages:
        raise ChatQuotaExceededError("Message limit reached for this chat")
    return message_count


async def submit_message(
    session: AsyncSession, *, chat: ChatSession, user_id: UUID, question: str, ai: AIService
) -> WorkspaceAnswer:
    await enforce_rate_limit(
        session,
        key=f"chat:{user_id}",
        limit=settings.chat_rate_limit,
        window_seconds=settings.chat_rate_limit_window_seconds,
    )
    await ensure_chat_capacity(session, chat_id=chat.id)
    messages = await list_recent_messages(session, chat_id=chat.id)
    history = [
        ChatMessage(role=ChatRole(message.role.value), content=message.content)
        for message in messages
    ]
    answer = await ai.ask_workspace(
        workspace_id=chat.workspace_id, query=question, chat_history=history
    )
    await save_turn(session, chat_id=chat.id, user_id=user_id, question=question, answer=answer)
    return answer


async def save_turn(
    session: AsyncSession, *, chat_id: UUID, user_id: UUID, question: str, answer: WorkspaceAnswer
) -> None:
    try:
        chat = await get_owned_chat_session(
            session, chat_id=chat_id, user_id=user_id, for_update=True
        )
        message_count = await ensure_chat_capacity(session, chat_id=chat.id)
        if message_count == 0 and chat.title == DEFAULT_CHAT_TITLE:
            chat.title = derive_chat_title(question)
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
    except Exception:
        await session.rollback()
        raise


async def clear_messages(
    session: AsyncSession, *, workspace_id: UUID, chat_id: UUID | None = None
) -> None:
    try:
        statement = delete(WorkspaceChatMessage).where(
            WorkspaceChatMessage.workspace_id == workspace_id
        )
        if chat_id is not None:
            statement = statement.where(WorkspaceChatMessage.chat_id == chat_id)
        await session.execute(statement)
        await session.commit()
    except SQLAlchemyError:
        await session.rollback()
        raise

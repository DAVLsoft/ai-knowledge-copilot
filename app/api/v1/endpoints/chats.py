from collections.abc import Sequence
from http import HTTPStatus
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from app.api.deps import AIServiceDep, CurrentUser, OwnedWorkspace, SessionDep
from app.exception_handlers import documented_errors
from app.models.chat_message import WorkspaceChatMessage
from app.models.chat_session import ChatSession
from app.schemas.chat_session import (
    ChatMessageCreate,
    ChatSessionCreate,
    ChatSessionRead,
    ChatSessionUpdate,
)
from app.schemas.workspace import WorkspaceChatMessageRead
from app.services import chat_history as chat_history_service
from app.services import chat_session as chat_session_service
from app.services.ai import WorkspaceAnswer

workspace_router = APIRouter(
    prefix="/workspaces",
    tags=["chats"],
    responses=documented_errors(HTTPStatus.NOT_FOUND),
)
router = APIRouter(
    prefix="/chats",
    tags=["chats"],
    responses=documented_errors(HTTPStatus.UNAUTHORIZED, HTTPStatus.NOT_FOUND),
)


async def require_owned_chat(chat_id: UUID, session: SessionDep, user: CurrentUser) -> ChatSession:
    return await chat_session_service.get_owned_chat_session(
        session, chat_id=chat_id, user_id=user.id
    )


OwnedChat = Annotated[ChatSession, Depends(require_owned_chat)]


@workspace_router.post(
    "/{workspace_id}/chats",  # noqa: FAST003 -- OwnedWorkspace reads the path parameter.
    response_model=ChatSessionRead,
    status_code=HTTPStatus.CREATED,
    responses=documented_errors(HTTPStatus.CONFLICT),
)
async def create_chat_session(
    session: SessionDep,
    workspace: OwnedWorkspace,
    current_user: CurrentUser,
    data: ChatSessionCreate,
) -> ChatSession:
    return await chat_session_service.create_chat_session(
        session=session,
        workspace_id=workspace.id,
        user_id=current_user.id,
        title=data.title,
    )


@workspace_router.get(
    "/{workspace_id}/chats",  # noqa: FAST003 -- OwnedWorkspace reads the path parameter.
    response_model=list[ChatSessionRead],
)
async def chat_sessions_list(
    session: SessionDep, workspace: OwnedWorkspace, current_user: CurrentUser
) -> Sequence[ChatSession]:
    return await chat_session_service.list_chat_sessions(
        session=session,
        workspace_id=workspace.id,
        user_id=current_user.id,
    )


@router.patch(
    "/{chat_id}",
    response_model=ChatSessionRead,
)
async def update_chat_session_title(
    session: SessionDep,
    chat_id: UUID,
    current_user: CurrentUser,
    data: ChatSessionUpdate,
) -> ChatSession:
    return await chat_session_service.update_chat_session_title(
        session=session,
        chat_id=chat_id,
        user_id=current_user.id,
        title=data.title,
    )


@router.delete("/{chat_id}", status_code=HTTPStatus.NO_CONTENT)
async def delete_chat_session(
    session: SessionDep,
    chat_id: UUID,
    current_user: CurrentUser,
) -> None:
    await chat_session_service.delete_chat_session(
        session=session,
        chat_id=chat_id,
        user_id=current_user.id,
    )


@router.post(
    "/{chat_id}/messages",  # noqa: FAST003 -- OwnedChat reads the path parameter.
    responses=documented_errors(
        HTTPStatus.BAD_REQUEST,
        HTTPStatus.CONFLICT,
        HTTPStatus.UNPROCESSABLE_ENTITY,
        HTTPStatus.TOO_MANY_REQUESTS,
        HTTPStatus.BAD_GATEWAY,
        HTTPStatus.SERVICE_UNAVAILABLE,
        HTTPStatus.GATEWAY_TIMEOUT,
        include_retry_after=True,
    ),
)
async def submit_chat_message(
    chat: OwnedChat,
    data: ChatMessageCreate,
    user: CurrentUser,
    session: SessionDep,
    ai: AIServiceDep,
) -> WorkspaceAnswer:
    return await chat_history_service.submit_message(
        session, chat=chat, user_id=user.id, question=data.question, ai=ai
    )


@router.get(
    "/{chat_id}/messages",  # noqa: FAST003 -- OwnedChat reads the path parameter.
    response_model=list[WorkspaceChatMessageRead],
    responses=documented_errors(HTTPStatus.UNPROCESSABLE_ENTITY),
)
async def list_chat_messages(
    chat: OwnedChat,
    session: SessionDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> Sequence[WorkspaceChatMessage]:
    return await chat_history_service.list_messages(
        session, workspace_id=chat.workspace_id, chat_id=chat.id, offset=offset, limit=limit
    )


@router.delete(
    "/{chat_id}/messages",
    status_code=HTTPStatus.NO_CONTENT,
    responses=documented_errors(HTTPStatus.UNPROCESSABLE_ENTITY),
)
async def clear_chat_messages(chat_id: UUID, session: SessionDep, user: CurrentUser) -> None:
    chat = await chat_session_service.get_owned_chat_session(
        session, chat_id=chat_id, user_id=user.id, for_update=True
    )
    await chat_history_service.clear_messages(
        session, workspace_id=chat.workspace_id, chat_id=chat.id
    )

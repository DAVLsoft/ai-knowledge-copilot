from collections.abc import Sequence
from http import HTTPStatus
from uuid import UUID

from fastapi import APIRouter

from app.api.deps import CurrentUser, OwnedWorkspace, SessionDep
from app.exception_handlers import documented_errors
from app.models.chat_session import ChatSession
from app.schemas.chat_session import ChatSessionCreate, ChatSessionRead, ChatSessionUpdate
from app.services import chat_session as chat_session_service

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

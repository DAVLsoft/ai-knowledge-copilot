from collections.abc import Sequence
from http import HTTPStatus
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, status

from app.api.deps import AIServiceDep, CurrentUser, SessionDep, StorageDep, require_owned_workspace
from app.core.errors import NotFoundError
from app.exception_handlers import documented_errors
from app.models.chat_message import WorkspaceChatMessage
from app.models.chat_session import ChatSession
from app.models.workspace import Workspace
from app.schemas.pagination import WorkspaceListResponse
from app.schemas.workspace import (
    ChatRequest,
    WorkspaceChatMessageRead,
    WorkspaceCreate,
    WorkspaceListParams,
    WorkspaceRead,
    WorkspaceUpdate,
)
from app.services import chat_history as chat_history_service
from app.services import chat_session as chat_session_service
from app.services import workspace as workspace_service
from app.services.ai import WorkspaceAnswer

router = APIRouter(
    prefix="/workspaces",
    tags=["workspaces"],
    responses=documented_errors(HTTPStatus.UNAUTHORIZED, HTTPStatus.UNPROCESSABLE_ENTITY),
)


async def _require_workspace_chat(
    session: SessionDep,
    workspace_id: UUID,
    chat_id: UUID,
    user: CurrentUser,
    *,
    for_update: bool = False,
) -> ChatSession:
    workspace = await require_owned_workspace(workspace_id, session, user)
    chat = await chat_session_service.get_owned_chat_session(
        session, chat_id=chat_id, user_id=user.id, for_update=for_update
    )
    if chat.workspace_id != workspace.id:
        raise NotFoundError("Chat session not found")
    return chat


@router.get("")
async def workspace_list(
    session: SessionDep,
    user: CurrentUser,
    params: Annotated[WorkspaceListParams, Query()],
) -> WorkspaceListResponse:
    """List workspaces owned by the authenticated user."""
    return await workspace_service.list_workspaces(
        session=session,
        owner_id=user.id,
        search=params.search,
        offset=params.offset,
        limit=params.limit,
        sort_by=params.sort_by,
        sort_order=params.sort_order,
    )


@router.post(
    "/{workspace_id}/chat",
    responses=documented_errors(
        HTTPStatus.BAD_REQUEST,
        HTTPStatus.NOT_FOUND,
        HTTPStatus.CONFLICT,
        HTTPStatus.TOO_MANY_REQUESTS,
        HTTPStatus.INTERNAL_SERVER_ERROR,
        HTTPStatus.BAD_GATEWAY,
        HTTPStatus.SERVICE_UNAVAILABLE,
        HTTPStatus.GATEWAY_TIMEOUT,
        include_retry_after=True,
    ),
)
async def query_workspace(
    workspace_id: UUID,
    data: ChatRequest,
    user: CurrentUser,
    session: SessionDep,
    ai: AIServiceDep,
) -> WorkspaceAnswer:
    """Ask a question in a chat belonging to this workspace."""
    chat = await _require_workspace_chat(session, workspace_id, data.chat_id, user)

    return await chat_history_service.submit_message(
        session, chat=chat, user_id=user.id, question=data.question, ai=ai
    )


@router.get(
    "/{workspace_id}/chat/history",
    response_model=list[WorkspaceChatMessageRead],
    responses=documented_errors(HTTPStatus.NOT_FOUND),
)
async def messages_list(
    session: SessionDep,
    workspace_id: UUID,
    user: CurrentUser,
    chat_id: Annotated[UUID, Query()],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> Sequence[WorkspaceChatMessage]:
    """List messages in a chat belonging to this workspace."""
    chat = await _require_workspace_chat(session, workspace_id, chat_id, user)
    return await chat_history_service.list_messages(
        session, chat_id=chat.id, offset=offset, limit=limit
    )


@router.delete(
    "/{workspace_id}/chat/history",
    status_code=status.HTTP_204_NO_CONTENT,
    responses=documented_errors(HTTPStatus.NOT_FOUND),
)
async def clear_history(
    session: SessionDep, workspace_id: UUID, user: CurrentUser, chat_id: Annotated[UUID, Query()]
) -> None:
    """Clear messages in a chat belonging to this workspace."""
    chat = await _require_workspace_chat(session, workspace_id, chat_id, user, for_update=True)
    await chat_history_service.clear_messages(session, chat_id=chat.id)


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceRead,
    responses=documented_errors(HTTPStatus.BAD_REQUEST, HTTPStatus.CONFLICT),
)
async def workspace_create(
    session: SessionDep, user: CurrentUser, data: WorkspaceCreate
) -> Workspace:
    """Create a workspace owned by the authenticated user."""
    return await workspace_service.create_workspace(
        session=session,
        owner_id=user.id,
        name=data.name,
    )


@router.patch(
    "/{workspace_id}",
    response_model=WorkspaceRead,
    responses=documented_errors(
        HTTPStatus.NOT_FOUND,
        HTTPStatus.CONFLICT,
    ),
)
async def workspace_update(
    workspace_id: UUID,
    data: WorkspaceUpdate,
    session: SessionDep,
    user: CurrentUser,
) -> Workspace:
    """Update an owned workspace."""

    workspace = await workspace_service.update_workspace(
        session=session,
        workspace_id=workspace_id,
        owner_id=user.id,
        name=data.name,
    )

    if workspace is None:
        raise NotFoundError("Workspace not found")

    return workspace


@router.delete(
    "/{workspace_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses=documented_errors(HTTPStatus.NOT_FOUND),
)
async def workspace_delete(
    workspace_id: UUID,
    session: SessionDep,
    user: CurrentUser,
    storage: StorageDep,
) -> None:
    """Delete an owned workspace and its related data."""

    deleted = await workspace_service.delete_workspace(
        session=session,
        workspace_id=workspace_id,
        owner_id=user.id,
        storage=storage,
    )

    if not deleted:
        raise NotFoundError("Workspace not found")

import uuid
from http import HTTPStatus
from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, File, Query, UploadFile, status

from app.api.deps import AIServiceDep, CurrentUser, SessionDep, StorageDep
from app.exception_handlers import documented_errors
from app.models import Document
from app.models.document import DocumentStatus
from app.schemas.document import DocumentRead
from app.services.document import (
    create_document,
    get_documents,
    process_document,
)
from app.services.document import (
    delete_document as delete_document_service,
)
from app.services.document import (
    retry_document as retry_document_service,
)

router = APIRouter(tags=["Documents"])


@router.post(
    "/workspaces/{workspace_id}/documents",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentRead,
)
async def upload_document(
    workspace_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    session: SessionDep,
    current_user: CurrentUser,
    ai_service: AIServiceDep,
    storage: StorageDep,
    file: Annotated[UploadFile, File()],
) -> Document:
    document = await create_document(
        session=session,
        workspace_id=workspace_id,
        user_id=current_user.id,
        file=file,
        storage=storage,
    )
    background_tasks.add_task(
        process_document,
        document.id,
        ai_service,
        storage,
    )
    return document


@router.get(
    "/workspaces/{workspace_id}/documents",
    status_code=status.HTTP_200_OK,
    response_model=list[DocumentRead],
)
async def list_documents(
    workspace_id: uuid.UUID,
    session: SessionDep,
    current_user: CurrentUser,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    search: Annotated[str | None, Query(max_length=255)] = None,
    document_status: Annotated[DocumentStatus | None, Query(alias="status")] = None,
    file_format: Annotated[
        Literal["pdf", "docx", "txt", "md"] | None,
        Query(alias="format"),
    ] = None,
    sort_by: Annotated[
        Literal["filename", "status", "created_at", "updated_at"],
        Query(),
    ] = "created_at",
    sort_order: Annotated[Literal["asc", "desc"], Query()] = "desc",
) -> list[Document]:
    return await get_documents(
        session=session,
        workspace_id=workspace_id,
        user_id=current_user.id,
        offset=offset,
        limit=limit,
        search=search,
        status=document_status,
        file_format=file_format,
        sort_by=sort_by,
        sort_order=sort_order,
    )


@router.post(
    "/documents/{document_id}/retry",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=DocumentRead,
    responses=documented_errors(
        HTTPStatus.UNAUTHORIZED,
        HTTPStatus.NOT_FOUND,
        HTTPStatus.CONFLICT,
        HTTPStatus.UNPROCESSABLE_ENTITY,
    ),
)
async def retry_document(
    document_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    session: SessionDep,
    current_user: CurrentUser,
    ai_service: AIServiceDep,
    storage: StorageDep,
) -> Document:
    document = await retry_document_service(session, document_id, current_user.id)
    background_tasks.add_task(
        process_document,
        document.id,
        ai_service,
        storage,
    )
    return document


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_document(
    document_id: uuid.UUID,
    session: SessionDep,
    current_user: CurrentUser,
    storage: StorageDep,
) -> None:
    await delete_document_service(
        session=session,
        document_id=document_id,
        user_id=current_user.id,
        storage=storage,
    )

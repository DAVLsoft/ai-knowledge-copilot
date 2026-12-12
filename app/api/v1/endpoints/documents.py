import asyncio
import uuid
from collections.abc import AsyncIterator
from http import HTTPStatus
from pathlib import Path
from typing import Annotated, BinaryIO
from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, File, Query, UploadFile, status
from fastapi.responses import StreamingResponse

from app.api.deps import AIServiceDep, CurrentUser, SessionDep, StorageDep
from app.core.config import settings
from app.exception_handlers import documented_errors
from app.models import Document
from app.schemas.document import DocumentListParams, DocumentRead
from app.schemas.pagination import DocumentListResponse
from app.services.document import (
    create_document,
    get_documents,
    open_document_content,
    process_document,
)
from app.services.document import (
    delete_document as delete_document_service,
)
from app.services.document import (
    retry_document as retry_document_service,
)
from app.services.rate_limit import enforce_rate_limit

router = APIRouter(tags=["Documents"])


@router.post(
    "/workspaces/{workspace_id}/documents",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentRead,
    responses=documented_errors(
        HTTPStatus.NOT_FOUND,
        HTTPStatus.CONFLICT,
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        HTTPStatus.TOO_MANY_REQUESTS,
    ),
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
    await enforce_rate_limit(
        session=session,
        key=f"upload:{current_user.id}",
        limit=settings.document_upload_rate_limit,
        window_seconds=settings.document_rate_limit_window_seconds,
    )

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
)
async def list_documents(
    workspace_id: uuid.UUID,
    session: SessionDep,
    current_user: CurrentUser,
    params: Annotated[DocumentListParams, Query()],
) -> DocumentListResponse:
    items, total = await get_documents(
        session=session,
        workspace_id=workspace_id,
        user_id=current_user.id,
        search=params.search,
        offset=params.offset,
        limit=params.limit,
        status=params.status,
        file_format=params.format,
        sort_by=params.sort_by,
        sort_order=params.sort_order,
    )

    return DocumentListResponse(
        items=[DocumentRead.model_validate(item) for item in items],
        total=total,
        limit=params.limit,
        offset=params.offset,
    )


async def _stream_file(file_stream: BinaryIO) -> AsyncIterator[bytes]:
    try:
        while chunk := await asyncio.to_thread(file_stream.read, 64 * 1024):
            yield chunk
    finally:
        await asyncio.to_thread(file_stream.close)


@router.get(
    "/workspaces/{workspace_id}/documents/{document_id}/content",
    responses=documented_errors(
        HTTPStatus.UNAUTHORIZED,
        HTTPStatus.NOT_FOUND,
    ),
)
async def get_document_content(
    session: SessionDep,
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    current_user: CurrentUser,
    storage: StorageDep,
) -> StreamingResponse:
    document, file_stream = await open_document_content(
        session=session,
        workspace_id=workspace_id,
        document_id=document_id,
        user_id=current_user.id,
        storage=storage,
    )

    content_types = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".txt": "text/plain",
        ".md": "text/markdown",
    }
    media_type = content_types.get(
        Path(document.filename).suffix.lower(),
        "application/octet-stream",
    )
    safe_filename = quote(document.filename, safe="")

    return StreamingResponse(
        _stream_file(file_stream),
        media_type=media_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": f"attachment; filename*=UTF-8''{safe_filename}",
        },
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
        HTTPStatus.TOO_MANY_REQUESTS,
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
    await enforce_rate_limit(
        session=session,
        key=f"retry:{current_user.id}",
        limit=settings.document_retry_rate_limit,
        window_seconds=settings.document_rate_limit_window_seconds,
    )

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

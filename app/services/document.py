import asyncio
import hashlib
import logging
import tempfile
import uuid
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from fastapi import UploadFile
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import (
    ConflictError,
    DocumentNotFoundError,
    DocumentQuotaExceededError,
    FileTooLargeError,
    UnprocessableEntityError,
    UnsupportedFileTypeError,
    WorkspaceNotFoundError,
)
from app.db.session import SessionLocal
from app.models.document import Document, DocumentStatus
from app.models.workspace import Workspace
from app.services.ai import SUPPORTED_EXTENSIONS, AIService, DocumentParsingError
from app.services.ai.extractors import extract_segments_from_bytes
from app.services.document_errors import DocumentLeaseLostError
from app.services.storage import StorageBackend

logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 10 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 1024 * 1024


async def _read_upload(file: UploadFile) -> tuple[bytes, str]:
    content = bytearray()
    digest = hashlib.sha256()

    while chunk := await file.read(min(UPLOAD_CHUNK_SIZE, MAX_FILE_SIZE - len(content) + 1)):
        if len(content) + len(chunk) > MAX_FILE_SIZE:
            raise FileTooLargeError("File size exceeds the maximum allowed size of 10 MB")

        digest.update(chunk)
        content.extend(chunk)

    if not content:
        raise DocumentParsingError("Document is empty")

    return bytes(content), digest.hexdigest()


async def ensure_document_quota(session: AsyncSession, workspace_id: uuid.UUID) -> None:
    await session.execute(
        select(Workspace.id).where(Workspace.id == workspace_id).with_for_update()
    )
    try:
        await _check_document_quota(session, workspace_id)
    except DocumentQuotaExceededError:
        await session.rollback()
        raise


async def _check_document_quota(session: AsyncSession, workspace_id: uuid.UUID) -> None:
    document_count = (
        await session.scalar(
            select(func.count())
            .select_from(Document)
            .where(
                Document.workspace_id == workspace_id,
                Document.status.in_((DocumentStatus.PENDING, DocumentStatus.PROCESSED)),
            )
        )
        or 0
    )
    if document_count >= settings.max_documents_per_workspace:
        raise DocumentQuotaExceededError("Document limit reached for this workspace")


async def create_document(
    session: AsyncSession,
    workspace_id: uuid.UUID,
    user_id: uuid.UUID,
    storage: StorageBackend,
    file: UploadFile,
) -> Document:
    try:
        workspace = await get_workspace(
            session=session,
            workspace_id=workspace_id,
            user_id=user_id,
        )

        filename = file.filename or "unnamed"
        if len(filename) > 255:
            raise UnprocessableEntityError("Filename must not exceed 255 characters")

        file_extension = Path(filename).suffix.lower()

        allowed_formats = ", ".join(
            extension.lstrip(".").upper() for extension in sorted(SUPPORTED_EXTENSIONS)
        )

        if file_extension not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(
                f"Unsupported file format. Allowed formats: {allowed_formats}"
            )

        await ensure_document_quota(session, workspace.id)

        content, sha256_hash = await _read_upload(file)
        duplicate_id = await session.scalar(
            select(Document.id).where(
                Document.workspace_id == workspace_id,
                Document.sha256_hash == sha256_hash,
            )
        )

        if duplicate_id is not None:
            raise ConflictError("A document with the same content already exists in this workspace")

        await asyncio.to_thread(extract_segments_from_bytes, content, filename)

        storage_key = f"documents/{uuid.uuid4()}{file_extension}"
        document = Document(
            workspace_id=workspace.id,
            filename=filename,
            file_path=storage_key,
            file_size_bytes=len(content),
            sha256_hash=sha256_hash,
            status=DocumentStatus.PENDING,
        )

        try:
            await storage.save(storage_key, content)
        except Exception:
            try:
                await storage.delete(storage_key)
            except Exception:
                logger.exception(
                    "Failed to clean up file %s after storage error",
                    storage_key,
                )
            raise

        try:
            session.add(document)
            await session.flush()
            await session.refresh(document)
            await session.commit()
        except Exception as exc:
            await session.rollback()

            try:
                await storage.delete(storage_key)
            except Exception:
                logger.exception(
                    "Failed to clean up file %s after database error",
                    storage_key,
                )

            if isinstance(exc, IntegrityError):
                original = exc.orig
                cause = getattr(original, "__cause__", None)
                constraint_name = getattr(original, "constraint_name", None) or getattr(
                    cause, "constraint_name", None
                )
                if constraint_name == "uq_documents_workspace_sha256":
                    raise ConflictError(
                        "A document with the same content already exists in this workspace"
                    ) from exc

            raise

        return document

    finally:
        await file.close()


async def process_document(
    document_id: uuid.UUID,
    ai_service: AIService,
    storage: StorageBackend,
) -> None:
    processing_token = uuid.uuid4()

    async with SessionLocal() as session:
        statement = (
            update(Document)
            .where(
                Document.id == document_id,
                Document.status == DocumentStatus.PENDING,
                Document.processing_token.is_(None),
            )
            .values(
                processing_token=processing_token,
                updated_at=datetime.now(UTC),
            )
            .returning(
                Document.workspace_id,
                Document.filename,
                Document.file_path,
            )
        )

        result = await session.execute(statement)
        document = result.mappings().one_or_none()
        await session.commit()

        if document is None:
            return

        ingestion_task = asyncio.create_task(
            _ingest_document(
                session=session,
                document_id=document_id,
                workspace_id=document["workspace_id"],
                filename=document["filename"],
                file_path=document["file_path"],
                processing_token=processing_token,
                ai_service=ai_service,
                storage=storage,
            ),
            name=f"document-ingestion-{document_id}",
        )

        heartbeat_task = asyncio.create_task(
            _heartbeat_document_lease(
                document_id=document_id,
                processing_token=processing_token,
            ),
            name=f"document-heartbeat-{document_id}",
        )

        try:
            done, _ = await asyncio.wait(
                (ingestion_task, heartbeat_task),
                return_when=asyncio.FIRST_COMPLETED,
            )

            if ingestion_task in done:
                await ingestion_task
            else:
                await heartbeat_task
                raise RuntimeError("Document heartbeat stopped unexpectedly")

        except DocumentLeaseLostError:
            logger.info(
                "Document processing lease lost for %s. Cancelling stale worker.",
                document_id,
            )

        finally:
            heartbeat_task.cancel()

            if not ingestion_task.done():
                ingestion_task.cancel()

            await asyncio.gather(
                heartbeat_task,
                ingestion_task,
                return_exceptions=True,
            )


async def _heartbeat_document_lease(
    document_id: uuid.UUID,
    processing_token: uuid.UUID,
) -> None:
    while True:
        await asyncio.sleep(settings.document_lease_heartbeat_interval_seconds)

        try:
            async with SessionLocal() as heartbeat_session:
                try:
                    statement = (
                        update(Document)
                        .where(
                            Document.id == document_id,
                            Document.status == DocumentStatus.PENDING,
                            Document.processing_token == processing_token,
                        )
                        .values(updated_at=datetime.now(UTC))
                        .returning(Document.id)
                    )

                    result = await heartbeat_session.execute(statement)
                    renewed_document_id = result.scalar_one_or_none()

                    await heartbeat_session.commit()

                except Exception:
                    await heartbeat_session.rollback()
                    raise

        except Exception:
            logger.exception(
                "Failed to renew processing lease for document %s",
                document_id,
            )
            continue

        if renewed_document_id is None:
            raise DocumentLeaseLostError("Document processing lease has been lost")

        logger.debug(
            "Processing lease renewed for document %s",
            document_id,
        )


async def _ingest_document(
    session: AsyncSession,
    document_id: uuid.UUID,
    workspace_id: uuid.UUID,
    filename: str,
    file_path: str,
    processing_token: uuid.UUID,
    ai_service: AIService,
    storage: StorageBackend,
) -> None:
    failure_reason: str | None = None

    try:
        file_content = await storage.read(file_path)

        with tempfile.TemporaryDirectory(prefix="ai-knowledge-copilot-") as temp_dir:
            suffix = Path(filename).suffix.lower()
            temp_path = Path(temp_dir) / f"document{suffix}"

            await asyncio.to_thread(
                temp_path.write_bytes,
                file_content,
            )

            await ai_service.ingest_document(
                document_id=document_id,
                workspace_id=workspace_id,
                file_path=temp_path,
                filename=filename,
                processing_token=processing_token,
            )

    except DocumentLeaseLostError:
        logger.info(
            "Document processing lease lost for %s. Skipping stale worker result.",
            document_id,
        )
        raise

    except Exception as exc:
        logger.exception(
            "Document ingestion failed for %s",
            document_id,
        )

        failure_reason = "Document processing failed"

        if isinstance(exc, DocumentParsingError):
            failure_reason = str(exc)[:255]

        status = DocumentStatus.FAILED

    else:
        status = DocumentStatus.PROCESSED

    statement = (
        update(Document)
        .where(
            Document.id == document_id,
            Document.status == DocumentStatus.PENDING,
            Document.processing_token == processing_token,
        )
        .values(
            status=status,
            failure_reason=failure_reason,
            processing_token=None,
            updated_at=datetime.now(UTC),
        )
    )

    try:
        statement = statement.returning(Document.id)

        result = await session.execute(statement)
        updated_document_id = result.scalar_one_or_none()

        await session.commit()

        if updated_document_id is None:
            logger.info(
                "Skipping stale processing result for document %s",
                document_id,
            )

    except Exception:
        await session.rollback()
        logger.exception(
            "Failed to save ingestion result for document %s",
            document_id,
        )
        raise


async def retry_document(
    session: AsyncSession,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
) -> Document:
    try:
        workspace_id = await session.scalar(
            select(Workspace.id)
            .join(Document, Document.workspace_id == Workspace.id)
            .where(Document.id == document_id, Workspace.owner_id == user_id)
            .with_for_update(of=Workspace)
        )
        if workspace_id is None:
            raise DocumentNotFoundError("Document not found")

        document = await session.scalar(
            select(Document)
            .where(Document.id == document_id, Document.workspace_id == workspace_id)
            .with_for_update()
        )

        if document is None:
            raise DocumentNotFoundError("Document not found")

        if document.status != DocumentStatus.FAILED:
            raise ConflictError("Only failed documents can be retried")

        await _check_document_quota(session, workspace_id)
        document.status = DocumentStatus.PENDING
        document.failure_reason = None
        document.processing_token = None
        document.updated_at = datetime.now(UTC)

        await session.flush()
        await session.refresh(document)
        await session.commit()

    except Exception:
        await session.rollback()
        raise

    return document


async def get_workspace(
    session: AsyncSession,
    workspace_id: uuid.UUID,
    user_id: uuid.UUID,
) -> Workspace:
    result = await session.execute(
        select(Workspace).where(
            Workspace.id == workspace_id,
            Workspace.owner_id == user_id,
        )
    )

    workspace = result.scalar_one_or_none()

    if workspace is None:
        raise WorkspaceNotFoundError("Workspace not found")

    return workspace


async def get_documents(
    session: AsyncSession,
    workspace_id: uuid.UUID,
    user_id: uuid.UUID,
    *,
    offset: int = 0,
    limit: int = 50,
    search: str | None = None,
    status: DocumentStatus | None = None,
    file_format: Literal["pdf", "docx", "txt", "md"] | None = None,
    sort_by: Literal["filename", "status", "created_at", "updated_at"] = "created_at",
    sort_order: Literal["asc", "desc"] = "desc",
) -> tuple[Sequence[Document], int]:
    await get_workspace(session, workspace_id, user_id)

    query = select(Document).where(Document.workspace_id == workspace_id)

    term = (search or "").strip()
    if term:
        query = query.where(Document.filename.icontains(term, autoescape=True))

    if status is not None:
        query = query.where(Document.status == status)

    if file_format is not None:
        query = query.where(Document.filename.iendswith(f".{file_format}"))

    total = await session.scalar(select(func.count()).select_from(query.subquery())) or 0

    if offset >= total:
        return [], total

    sort_columns = {
        "filename": Document.filename,
        "status": Document.status,
        "created_at": Document.created_at,
        "updated_at": Document.updated_at,
    }

    sort_column = sort_columns[sort_by]
    ordering = sort_column.desc() if sort_order == "desc" else sort_column.asc()

    result = await session.scalars(
        query.order_by(ordering, Document.id).offset(offset).limit(limit)
    )

    return result.all(), total


async def delete_document(
    session: AsyncSession,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
    storage: StorageBackend,
) -> None:
    result = await session.execute(
        select(Document)
        .join(Workspace, Document.workspace_id == Workspace.id)
        .where(
            Document.id == document_id,
            Workspace.owner_id == user_id,
        )
        .with_for_update(of=Document)
    )

    document = result.scalar_one_or_none()

    if document is None:
        raise DocumentNotFoundError("Document not found")

    storage_key = document.file_path
    file_content: bytes | None = None
    deletion_attempted = False

    try:
        if await storage.exists(storage_key):
            with suppress(FileNotFoundError):
                file_content = await storage.read(storage_key)

        deletion_attempted = True
        await storage.delete(storage_key)

        await session.delete(document)
        await session.commit()

    except Exception:
        await session.rollback()

        if deletion_attempted and file_content is not None:
            try:
                await storage.save(storage_key, file_content)
            except Exception:
                logger.exception(
                    "Failed to restore file %s after document deletion error",
                    storage_key,
                )

        raise


async def recover_stale_pending_documents(
    session: AsyncSession,
    timeout_seconds: int,
) -> int:
    """Mark stale pending documents as failed using token-guarded recovery."""
    cutoff = datetime.now(UTC) - timedelta(seconds=timeout_seconds)

    failure_reason = (
        f"Document processing timed out after {timeout_seconds} seconds. Please retry the document."
    )[:255]

    statement = (
        select(Document.id, Document.processing_token)
        .where(
            Document.status == DocumentStatus.PENDING,
            Document.updated_at < cutoff,
        )
        .with_for_update(skip_locked=True)
    )

    recovered_ids: list[uuid.UUID] = []

    try:
        result = await session.execute(statement)
        stale_documents = result.all()

        recovery_time = datetime.now(UTC)

        for document_id, processing_token in stale_documents:
            recovery_statement = (
                update(Document)
                .where(
                    Document.id == document_id,
                    Document.status == DocumentStatus.PENDING,
                    Document.updated_at < cutoff,
                    Document.processing_token.is_not_distinct_from(processing_token),
                )
                .values(
                    status=DocumentStatus.FAILED,
                    failure_reason=failure_reason,
                    processing_token=None,
                    updated_at=recovery_time,
                )
                .returning(Document.id)
            )

            recovery_result = await session.execute(recovery_statement)
            recovered_id = recovery_result.scalar_one_or_none()

            if recovered_id is not None:
                recovered_ids.append(recovered_id)

        await session.commit()

    except Exception:
        await session.rollback()
        raise

    return len(recovered_ids)

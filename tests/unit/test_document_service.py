import asyncio
import uuid
from io import BytesIO
from pathlib import Path
from typing import Literal, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import UploadFile
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

import app.services.document as document_service
from app.core.errors import (
    DocumentNotFoundError,
    FileTooLargeError,
    UnprocessableEntityError,
    UnsupportedFileTypeError,
    WorkspaceNotFoundError,
)
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import EMBEDDING_DIMENSIONS
from app.services.ai import (
    AIService,
    BatchedEmbeddingService,
    DeterministicEmbeddingProvider,
    DocumentParsingError,
    PgVectorAIService,
)
from app.services.document_errors import DocumentLeaseLostError
from app.services.storage import LocalStorage, StorageBackend


def make_session() -> MagicMock:
    session = MagicMock()
    session.add = MagicMock()
    session.execute = AsyncMock()
    session.scalar = AsyncMock(return_value=None)
    session.delete = AsyncMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    session.rollback = AsyncMock()
    return session


def make_file(filename: str = "report.txt") -> UploadFile:
    return UploadFile(
        filename=filename,
        file=BytesIO(b"Test document"),
    )


def make_claim_result(document: Document) -> MagicMock:
    result = MagicMock()
    result.mappings.return_value.one_or_none.return_value = {
        "workspace_id": document.workspace_id,
        "filename": document.filename,
        "file_path": document.file_path,
    }
    return result


def make_final_result(document_id: uuid.UUID | None) -> MagicMock:
    result = MagicMock()
    result.scalar_one_or_none.return_value = document_id
    return result


@pytest.fixture
def workspace() -> MagicMock:
    return MagicMock(id=uuid.uuid4())


@pytest.fixture
def session() -> MagicMock:
    return make_session()


@pytest.fixture
def storage(tmp_path: Path) -> LocalStorage:
    return LocalStorage(tmp_path)


async def test_read_upload_rejects_empty_file() -> None:
    with BytesIO() as source:
        file = UploadFile(filename="empty.txt", file=source)

        with pytest.raises(DocumentParsingError, match="Document is empty"):
            await document_service._read_upload(file)


async def test_read_upload_accepts_exact_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(document_service, "MAX_FILE_SIZE", 8)
    monkeypatch.setattr(document_service, "UPLOAD_CHUNK_SIZE", 3)

    content = b"abcdefgh"
    with BytesIO(content) as source:
        file = UploadFile(filename="at-limit.txt", file=source)
        data, _ = await document_service._read_upload(file)
        assert data == content


async def test_read_upload_hashes_all_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(document_service, "UPLOAD_CHUNK_SIZE", 2)

    with BytesIO(b"abc") as source:
        file = UploadFile(filename="hash.txt", file=source)
        content, digest = await document_service._read_upload(file)

    assert content == b"abc"
    assert digest == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


async def test_read_upload_stops_after_exceeding_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(document_service, "MAX_FILE_SIZE", 8)
    monkeypatch.setattr(document_service, "UPLOAD_CHUNK_SIZE", 3)

    with BytesIO(b"abcdefghijkl") as source:
        file = UploadFile(filename="oversized.txt", file=source)

        with pytest.raises(FileTooLargeError):
            await document_service._read_upload(file)

        assert source.tell() == 9


async def test_create_document_success(
    monkeypatch: pytest.MonkeyPatch,
    workspace: MagicMock,
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    file = make_file()

    monkeypatch.setattr(
        document_service,
        "get_workspace",
        AsyncMock(return_value=workspace),
    )

    document = await document_service.create_document(
        session=cast(AsyncSession, session),
        workspace_id=workspace.id,
        user_id=uuid.uuid4(),
        storage=storage,
        file=file,
    )

    assert document.status == DocumentStatus.PENDING
    assert document.file_path.startswith("documents/")
    assert document.file_path.endswith(".txt")

    assert await storage.exists(document.file_path)
    assert await storage.read(document.file_path) == b"Test document"

    session.add.assert_called_once_with(document)
    session.flush.assert_awaited_once()
    session.commit.assert_awaited_once()
    session.refresh.assert_awaited_once_with(document)

    assert file.file.closed


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (DocumentParsingError("PDF is password-protected"), "PDF is password-protected"),
        (RuntimeError("Internal details"), "Document processing failed"),
        (None, None),
    ],
)
async def test_process_document(
    monkeypatch: pytest.MonkeyPatch,
    session: MagicMock,
    storage: StorageBackend,
    error: Exception | None,
    reason: str | None,
) -> None:
    document = Document(
        id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        filename="report.pdf",
        file_path="documents/report.pdf",
        status=DocumentStatus.PENDING,
    )

    await storage.save(document.file_path, b"Test PDF content")

    session.execute = AsyncMock(
        side_effect=[
            make_claim_result(document),
            make_final_result(document.id),
        ]
    )

    session_context = MagicMock()
    session_context.__aenter__.return_value = session

    monkeypatch.setattr(
        document_service,
        "SessionLocal",
        MagicMock(return_value=session_context),
    )

    ai_service = MagicMock()
    ai_service.ingest_document = AsyncMock(side_effect=error)

    await document_service.process_document(
        document.id,
        cast(AIService, ai_service),
        storage,
    )

    ai_service.ingest_document.assert_awaited_once()

    call_kwargs = ai_service.ingest_document.await_args.kwargs

    claim_statement = session.execute.await_args_list[0].args[0]
    claim_params = claim_statement.compile().params

    assert call_kwargs["processing_token"] == claim_params["processing_token"]
    assert call_kwargs["document_id"] == document.id
    assert call_kwargs["workspace_id"] == document.workspace_id
    assert call_kwargs["filename"] == document.filename
    assert call_kwargs["file_path"].name == "document.pdf"
    assert call_kwargs["file_path"].exists() is False

    assert session.execute.await_count == 2
    assert session.commit.await_count == 2

    claim_statement = session.execute.await_args_list[0].args[0]
    final_statement = session.execute.await_args_list[1].args[0]

    assert "processing_token" in str(claim_statement)
    assert "processing_token" in str(final_statement)

    params = final_statement.compile().params

    expected_status = DocumentStatus.FAILED if error else DocumentStatus.PROCESSED

    assert params["status"] == expected_status
    assert params["failure_reason"] == reason
    assert params["processing_token"] is None

    session_context.__aexit__.assert_awaited_once()


async def test_process_document_skips_stale_processing_result(
    monkeypatch: pytest.MonkeyPatch,
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    document = Document(
        id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        filename="report.txt",
        file_path="documents/report.txt",
        status=DocumentStatus.PENDING,
    )

    await storage.save(document.file_path, b"Test document content")

    session.execute = AsyncMock(
        side_effect=[
            make_claim_result(document),
            make_final_result(None),
        ]
    )

    session_context = MagicMock()
    session_context.__aenter__.return_value = session

    monkeypatch.setattr(
        document_service,
        "SessionLocal",
        MagicMock(return_value=session_context),
    )

    ai_service = MagicMock()
    ai_service.ingest_document = AsyncMock()

    await document_service.process_document(
        document.id,
        cast(AIService, ai_service),
        storage,
    )

    ai_service.ingest_document.assert_awaited_once()

    assert session.execute.await_count == 2
    assert session.commit.await_count == 2
    session.rollback.assert_not_awaited()

    final_statement = session.execute.await_args_list[1].args[0]

    where_clause = final_statement.whereclause

    assert where_clause is not None

    where_sql = str(where_clause)

    assert "documents.id =" in where_sql
    assert "documents.status =" in where_sql
    assert "documents.processing_token =" in where_sql

    where_params = where_clause.compile().params

    assert any(
        "processing_token" in name and value is not None for name, value in where_params.items()
    )

    assert "RETURNING documents.id" in str(final_statement)

    session_context.__aexit__.assert_awaited_once()


async def test_process_document_skips_already_claimed_document(
    monkeypatch: pytest.MonkeyPatch,
    session: MagicMock,
) -> None:
    document = Document(
        id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        filename="report.txt",
        file_path="documents/report.txt",
        status=DocumentStatus.PENDING,
        processing_token=uuid.uuid4(),
    )

    result = MagicMock()
    result.mappings.return_value.one_or_none.return_value = None
    session.execute = AsyncMock(return_value=result)

    session_context = MagicMock()
    session_context.__aenter__.return_value = session

    monkeypatch.setattr(
        document_service,
        "SessionLocal",
        MagicMock(return_value=session_context),
    )

    ai_service = MagicMock()
    ai_service.ingest_document = AsyncMock()

    await document_service.process_document(
        document.id,
        cast(AIService, ai_service),
        MagicMock(),
    )

    ai_service.ingest_document.assert_not_awaited()

    session.execute.assert_awaited_once()
    session.commit.assert_awaited_once()

    statement = session.execute.await_args.args[0]
    where_clause = str(statement.whereclause)

    assert "documents.id =" in where_clause
    assert "documents.status =" in where_clause
    assert "documents.processing_token IS NULL" in where_clause

    session_context.__aexit__.assert_awaited_once()


async def test_process_document_skips_final_update_when_lease_is_lost(
    monkeypatch: pytest.MonkeyPatch,
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    document = Document(
        id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        filename="report.txt",
        file_path="documents/report.txt",
        status=DocumentStatus.PENDING,
    )

    await storage.save(document.file_path, b"Test document content")

    session.execute = AsyncMock(
        return_value=make_claim_result(document),
    )

    session_context = MagicMock()
    session_context.__aenter__.return_value = session

    monkeypatch.setattr(
        document_service,
        "SessionLocal",
        MagicMock(return_value=session_context),
    )

    ai_service = MagicMock()
    ai_service.ingest_document = AsyncMock(
        side_effect=DocumentLeaseLostError("Document processing lease has been lost"),
    )

    await document_service.process_document(
        document.id,
        cast(AIService, ai_service),
        storage,
    )

    ai_service.ingest_document.assert_awaited_once()

    assert session.execute.await_count == 1
    assert session.commit.await_count == 1

    session.rollback.assert_not_awaited()
    session_context.__aexit__.assert_awaited_once()


async def test_heartbeat_document_lease_renews_matching_token(
    monkeypatch: pytest.MonkeyPatch,
    session: MagicMock,
) -> None:
    document_id = uuid.uuid4()
    processing_token = uuid.uuid4()

    result = MagicMock()
    result.scalar_one_or_none.return_value = document_id
    session.execute = AsyncMock(return_value=result)

    session_context = MagicMock()
    session_context.__aenter__.return_value = session

    monkeypatch.setattr(
        document_service,
        "SessionLocal",
        MagicMock(return_value=session_context),
    )

    monkeypatch.setattr(
        asyncio,
        "sleep",
        AsyncMock(
            side_effect=[None, asyncio.CancelledError()],
        ),
    )

    with pytest.raises(asyncio.CancelledError):
        await document_service._heartbeat_document_lease(
            document_id,
            processing_token,
        )

    session.execute.assert_awaited_once()
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()

    statement = session.execute.await_args.args[0]
    statement_sql = str(statement)

    assert "documents.id =" in statement_sql
    assert "documents.status =" in statement_sql
    assert "documents.processing_token =" in statement_sql
    assert "updated_at" in statement_sql

    params = statement.compile().params

    assert document_id in params.values()
    assert processing_token in params.values()

    session_context.__aexit__.assert_awaited_once()


async def test_heartbeat_document_lease_raises_when_token_is_lost(
    monkeypatch: pytest.MonkeyPatch,
    session: MagicMock,
) -> None:
    document_id = uuid.uuid4()
    processing_token = uuid.uuid4()

    result = MagicMock()
    result.scalar_one_or_none.return_value = None
    session.execute = AsyncMock(return_value=result)

    session_context = MagicMock()
    session_context.__aenter__.return_value = session

    monkeypatch.setattr(
        document_service,
        "SessionLocal",
        MagicMock(return_value=session_context),
    )

    monkeypatch.setattr(
        asyncio,
        "sleep",
        AsyncMock(return_value=None),
    )

    with pytest.raises(
        DocumentLeaseLostError,
        match="lease has been lost",
    ):
        await document_service._heartbeat_document_lease(
            document_id,
            processing_token,
        )

    session.execute.assert_awaited_once()
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()

    statement = session.execute.await_args.args[0]
    params = statement.compile().params

    assert document_id in params.values()
    assert processing_token in params.values()

    session_context.__aexit__.assert_awaited_once()


async def test_process_document_cancels_ingestion_when_heartbeat_lease_is_lost(
    monkeypatch: pytest.MonkeyPatch,
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    document = Document(
        id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        filename="report.txt",
        file_path="documents/report.txt",
        status=DocumentStatus.PENDING,
    )

    await storage.save(document.file_path, b"Test document content")

    session.execute = AsyncMock(
        return_value=make_claim_result(document),
    )

    session_context = MagicMock()
    session_context.__aenter__.return_value = session

    monkeypatch.setattr(
        document_service,
        "SessionLocal",
        MagicMock(return_value=session_context),
    )

    ingestion_started = asyncio.Event()
    ingestion_cancelled = asyncio.Event()

    async def blocked_ingestion(**kwargs: object) -> None:
        ingestion_started.set()

        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            ingestion_cancelled.set()
            raise

    async def lose_lease(
        document_id: uuid.UUID,
        processing_token: uuid.UUID,
    ) -> None:
        await ingestion_started.wait()

        raise DocumentLeaseLostError("Document processing lease has been lost")

    monkeypatch.setattr(
        document_service,
        "_heartbeat_document_lease",
        lose_lease,
    )

    ai_service = MagicMock()
    ai_service.ingest_document = AsyncMock(
        side_effect=blocked_ingestion,
    )

    await document_service.process_document(
        document.id,
        cast(AIService, ai_service),
        storage,
    )

    ai_service.ingest_document.assert_awaited_once()

    assert ingestion_started.is_set()
    assert ingestion_cancelled.is_set()

    session.execute.assert_awaited_once()
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()

    session_context.__aexit__.assert_awaited_once()


async def test_retry_document_clears_processing_token(
    session: MagicMock,
) -> None:
    processing_token = uuid.uuid4()

    document = Document(
        id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        filename="report.txt",
        file_path="documents/report.txt",
        status=DocumentStatus.FAILED,
        failure_reason="Document processing timed out",
        processing_token=processing_token,
    )

    session.scalar = AsyncMock(
        side_effect=[
            document.workspace_id,
            document,
            0,
        ]
    )

    result = await document_service.retry_document(
        session=cast(AsyncSession, session),
        document_id=document.id,
        user_id=uuid.uuid4(),
    )

    assert result is document
    assert document.status == DocumentStatus.PENDING
    assert document.failure_reason is None
    assert document.processing_token is None

    assert session.scalar.await_count == 3
    session.flush.assert_awaited_once()
    session.refresh.assert_awaited_once_with(document)
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()


async def test_create_document_rejects_long_filename_before_reading_file(
    monkeypatch: pytest.MonkeyPatch,
    workspace: MagicMock,
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    file = make_file("x" * 252 + ".txt")
    read = AsyncMock()
    monkeypatch.setattr(file, "read", read)
    monkeypatch.setattr(document_service, "get_workspace", AsyncMock(return_value=workspace))
    save = AsyncMock()
    monkeypatch.setattr(storage, "save", save)

    with pytest.raises(UnprocessableEntityError, match="Filename must not exceed 255 characters"):
        await document_service.create_document(
            session=cast(AsyncSession, session),
            workspace_id=workspace.id,
            user_id=uuid.uuid4(),
            storage=storage,
            file=file,
        )

    read.assert_not_awaited()
    save.assert_not_awaited()
    session.add.assert_not_called()
    assert file.file.closed


async def test_create_document_unsupported_file_type(
    monkeypatch: pytest.MonkeyPatch,
    workspace: MagicMock,
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    file = make_file("report.exe")

    monkeypatch.setattr(
        document_service,
        "get_workspace",
        AsyncMock(return_value=workspace),
    )

    save_mock = AsyncMock()
    monkeypatch.setattr(storage, "save", save_mock)

    with pytest.raises(UnsupportedFileTypeError):
        await document_service.create_document(
            session=cast(AsyncSession, session),
            workspace_id=workspace.id,
            user_id=uuid.uuid4(),
            storage=storage,
            file=file,
        )

    save_mock.assert_not_awaited()
    session.add.assert_not_called()
    session.commit.assert_not_awaited()
    assert file.file.closed


async def test_create_document_commit_error_deletes_file(
    monkeypatch: pytest.MonkeyPatch,
    workspace: MagicMock,
    session: MagicMock,
    storage: LocalStorage,
) -> None:
    file = make_file()

    monkeypatch.setattr(
        document_service,
        "get_workspace",
        AsyncMock(return_value=workspace),
    )

    session.commit.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await document_service.create_document(
            session=cast(AsyncSession, session),
            workspace_id=workspace.id,
            user_id=uuid.uuid4(),
            storage=storage,
            file=file,
        )

    session.add.assert_called_once()
    session.flush.assert_awaited_once()
    session.refresh.assert_awaited_once()
    session.commit.assert_awaited_once()
    session.rollback.assert_awaited_once()

    documents_dir = storage.get_path("documents")
    assert not documents_dir.exists() or not any(documents_dir.iterdir())

    assert file.file.closed


async def test_create_document_file_too_large(
    monkeypatch: pytest.MonkeyPatch,
    workspace: MagicMock,
    session: MagicMock,
    storage: LocalStorage,
) -> None:
    file = make_file()

    monkeypatch.setattr(
        document_service,
        "get_workspace",
        AsyncMock(return_value=workspace),
    )

    monkeypatch.setattr(
        document_service,
        "_read_upload",
        AsyncMock(
            side_effect=FileTooLargeError("File size exceeds the maximum allowed size of 10 MB")
        ),
    )

    with pytest.raises(FileTooLargeError):
        await document_service.create_document(
            session=cast(AsyncSession, session),
            workspace_id=workspace.id,
            user_id=uuid.uuid4(),
            storage=storage,
            file=file,
        )

    session.add.assert_not_called()
    session.flush.assert_not_awaited()
    session.commit.assert_not_awaited()

    documents_dir = storage.get_path("documents")
    assert not documents_dir.exists() or not any(documents_dir.iterdir())

    assert file.file.closed


async def test_ingest_document_failed_status_commit_error(
    monkeypatch: pytest.MonkeyPatch,
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    document = Document(
        id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        filename="report.txt",
        file_path="documents/report.txt",
        status=DocumentStatus.PENDING,
    )

    await storage.save(document.file_path, b"Test document content")

    ai_service = MagicMock()
    ai_service.ingest_document = AsyncMock(side_effect=RuntimeError("Ingestion failed"))

    session.execute = AsyncMock(
        side_effect=[
            make_claim_result(document),
            make_final_result(document.id),
        ]
    )

    session.commit.side_effect = [
        None,
        RuntimeError("Status update failed"),
    ]

    session_context = MagicMock()
    session_context.__aenter__.return_value = session

    monkeypatch.setattr(
        document_service,
        "SessionLocal",
        MagicMock(return_value=session_context),
    )

    with pytest.raises(RuntimeError, match="Status update failed"):
        await document_service.process_document(
            document.id,
            cast(AIService, ai_service),
            storage,
        )

    ai_service.ingest_document.assert_awaited_once()

    assert session.execute.await_count == 2
    assert session.commit.await_count == 2
    session.rollback.assert_awaited_once()

    final_statement = str(session.execute.await_args_list[1].args[0])

    assert "processing_token" in final_statement
    assert "failure_reason" in final_statement

    session_context.__aexit__.assert_awaited_once()


async def test_get_workspace_success(
    workspace: MagicMock,
) -> None:
    session = MagicMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = workspace
    session.execute = AsyncMock(return_value=result)

    found = await document_service.get_workspace(
        session=cast(AsyncSession, session),
        workspace_id=workspace.id,
        user_id=uuid.uuid4(),
    )

    assert found is workspace
    session.execute.assert_awaited_once()


async def test_get_workspace_not_found() -> None:
    session = MagicMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = None
    session.execute = AsyncMock(return_value=result)

    with pytest.raises(WorkspaceNotFoundError):
        await document_service.get_workspace(
            session=cast(AsyncSession, session),
            workspace_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
        )

    session.execute.assert_awaited_once()


@pytest.mark.parametrize(
    ("offset", "sort_order"),
    [(0, "asc"), (0, "desc"), (2**63, "asc")],
    ids=["ascending", "descending", "past-end"],
)
async def test_get_documents_success(
    workspace: MagicMock,
    offset: int,
    sort_order: Literal["asc", "desc"],
) -> None:
    session = MagicMock()

    workspace_result = MagicMock()
    workspace_result.scalar_one_or_none.return_value = workspace

    documents = [MagicMock(spec=Document), MagicMock(spec=Document)]

    documents_result = MagicMock()
    documents_result.all.return_value = documents

    session.execute = AsyncMock(return_value=workspace_result)
    session.scalar = AsyncMock(return_value=3)
    session.scalars = AsyncMock(return_value=documents_result)

    found, total = await document_service.get_documents(
        session=cast(AsyncSession, session),
        workspace_id=workspace.id,
        user_id=uuid.uuid4(),
        offset=offset,
        sort_by="filename",
        sort_order=sort_order,
    )

    assert total == 3
    session.execute.assert_awaited_once()
    session.scalar.assert_awaited_once()

    if offset == 0:
        assert found == documents
        session.scalars.assert_awaited_once()
        statement = session.scalars.await_args.args[0]
        assert f"ORDER BY documents.filename {sort_order.upper()}, documents.id" in str(statement)
    else:
        assert found == []
        session.scalars.assert_not_awaited()


async def test_delete_document_removes_database_record_and_file(
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    storage_key = "documents/test-document.txt"
    await storage.save(storage_key, b"Test document")

    document = MagicMock(spec=Document)
    document.id = uuid.uuid4()
    document.file_path = storage_key

    result = MagicMock()
    result.scalar_one_or_none.return_value = document
    session.execute.return_value = result

    await document_service.delete_document(
        session=cast(AsyncSession, session),
        document_id=document.id,
        user_id=uuid.uuid4(),
        storage=storage,
    )

    assert not await storage.exists(storage_key)
    session.delete.assert_awaited_once_with(document)
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()


async def test_delete_document_not_found(
    storage: StorageBackend,
) -> None:
    session = MagicMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = None
    session.execute = AsyncMock(return_value=result)
    session.delete = AsyncMock()
    session.commit = AsyncMock()

    with pytest.raises(DocumentNotFoundError):
        await document_service.delete_document(
            session=cast(AsyncSession, session),
            document_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            storage=storage,
        )

    session.delete.assert_not_awaited()
    session.commit.assert_not_awaited()


async def test_delete_document_commit_error(
    storage: StorageBackend,
) -> None:
    session = MagicMock()

    storage_key = "documents/report.txt"
    await storage.save(storage_key, b"Test document")

    document = Document(
        workspace_id=uuid.uuid4(),
        filename="report.txt",
        file_path=storage_key,
        status=DocumentStatus.PROCESSED,
    )

    result = MagicMock()
    result.scalar_one_or_none.return_value = document
    session.execute = AsyncMock(return_value=result)
    session.delete = AsyncMock()
    session.commit = AsyncMock(side_effect=RuntimeError("Database error"))
    session.rollback = AsyncMock()

    with pytest.raises(RuntimeError, match="Database error"):
        await document_service.delete_document(
            session=cast(AsyncSession, session),
            document_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            storage=storage,
        )

    session.delete.assert_awaited_once_with(document)
    session.commit.assert_awaited_once()
    session.rollback.assert_awaited_once()

    assert await storage.exists(storage_key)
    assert await storage.read(storage_key) == b"Test document"


async def test_delete_document_when_file_is_missing(
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    storage_key = "documents/missing.txt"

    document = MagicMock(spec=Document)
    document.id = uuid.uuid4()
    document.file_path = storage_key

    result = MagicMock()
    result.scalar_one_or_none.return_value = document
    session.execute.return_value = result

    assert not await storage.exists(storage_key)

    await document_service.delete_document(
        session=cast(AsyncSession, session),
        document_id=document.id,
        user_id=uuid.uuid4(),
        storage=storage,
    )

    assert not await storage.exists(storage_key)
    session.delete.assert_awaited_once_with(document)
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()


async def test_delete_document_restores_file_on_database_error(
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    storage_key = "documents/restore.txt"
    original_content = b"Important document"

    await storage.save(storage_key, original_content)

    document = MagicMock(spec=Document)
    document.id = uuid.uuid4()
    document.file_path = storage_key

    result = MagicMock()
    result.scalar_one_or_none.return_value = document
    session.execute.return_value = result

    session.commit.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await document_service.delete_document(
            session=cast(AsyncSession, session),
            document_id=document.id,
            user_id=uuid.uuid4(),
            storage=storage,
        )

    session.delete.assert_awaited_once_with(document)
    session.rollback.assert_awaited_once()

    assert await storage.exists(storage_key)
    assert await storage.read(storage_key) == original_content


async def test_delete_document_storage_error(
    session: MagicMock,
    storage: StorageBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_key = "documents/delete-error.txt"
    await storage.save(storage_key, b"Test document")

    document = MagicMock(spec=Document)
    document.id = uuid.uuid4()
    document.file_path = storage_key

    result = MagicMock()
    result.scalar_one_or_none.return_value = document
    session.execute.return_value = result

    delete_mock = AsyncMock(side_effect=RuntimeError("Storage delete failed"))
    monkeypatch.setattr(storage, "delete", delete_mock)

    with pytest.raises(RuntimeError, match="Storage delete failed"):
        await document_service.delete_document(
            session=cast(AsyncSession, session),
            document_id=document.id,
            user_id=uuid.uuid4(),
            storage=storage,
        )

    delete_mock.assert_awaited_once_with(storage_key)
    session.delete.assert_not_awaited()
    session.commit.assert_not_awaited()

    assert await storage.exists(storage_key)


async def test_create_document_database_error_cleans_up_file(
    monkeypatch: pytest.MonkeyPatch,
    workspace: MagicMock,
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    file = make_file()

    monkeypatch.setattr(
        document_service,
        "get_workspace",
        AsyncMock(return_value=workspace),
    )

    session.commit.side_effect = RuntimeError("Database error")

    ai_service = MagicMock()
    ai_service.ingest_document = AsyncMock()

    with pytest.raises(RuntimeError, match="Database error"):
        await document_service.create_document(
            session=cast(AsyncSession, session),
            workspace_id=workspace.id,
            user_id=uuid.uuid4(),
            storage=storage,
            file=file,
        )

    document = session.add.call_args.args[0]
    storage_key = document.file_path

    assert storage_key.startswith("documents/")
    assert not await storage.exists(storage_key)

    session.rollback.assert_awaited_once()
    session.commit.assert_awaited_once()
    session.flush.assert_awaited_once()
    session.refresh.assert_awaited_once()

    ai_service.ingest_document.assert_not_awaited()
    assert file.file.closed


async def test_create_document_storage_error_cleans_up_file(
    monkeypatch: pytest.MonkeyPatch,
    workspace: MagicMock,
    session: MagicMock,
    storage: StorageBackend,
) -> None:
    file = make_file()
    saved_keys: list[str] = []

    monkeypatch.setattr(
        document_service,
        "get_workspace",
        AsyncMock(return_value=workspace),
    )

    original_save = storage.save

    async def failing_save(key: str, data: bytes) -> None:
        saved_keys.append(key)
        await original_save(key, data)
        raise RuntimeError("Storage write failed")

    monkeypatch.setattr(storage, "save", failing_save)

    ai_service = MagicMock()
    ai_service.ingest_document = AsyncMock()

    with pytest.raises(RuntimeError, match="Storage write failed"):
        await document_service.create_document(
            session=cast(AsyncSession, session),
            workspace_id=workspace.id,
            user_id=uuid.uuid4(),
            storage=storage,
            file=file,
        )

    assert len(saved_keys) == 1
    assert not await storage.exists(saved_keys[0])

    session.add.assert_not_called()
    session.commit.assert_not_awaited()
    ai_service.ingest_document.assert_not_awaited()

    assert file.file.closed


@pytest.mark.parametrize(
    ("recovered_ids", "expected_count"),
    [
        ([uuid.uuid4(), uuid.uuid4()], 2),
        ([uuid.uuid4()], 1),
        ([], 0),
    ],
    ids=["multiple-recovered", "single-recovered", "nothing-to-recover"],
)
async def test_recover_stale_pending_documents_returns_count(
    session: MagicMock,
    recovered_ids: list[uuid.UUID],
    expected_count: int,
) -> None:
    stale_documents = [(document_id, uuid.uuid4()) for document_id in recovered_ids]

    select_result = MagicMock()
    select_result.all.return_value = stale_documents

    update_results = []

    for document_id, _ in stale_documents:
        update_result = MagicMock()
        update_result.scalar_one_or_none.return_value = document_id
        update_results.append(update_result)

    session.execute.side_effect = [select_result, *update_results]

    count = await document_service.recover_stale_pending_documents(
        cast(AsyncSession, session),
        timeout_seconds=300,
    )

    assert count == expected_count
    assert session.execute.await_count == 1 + expected_count
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()

    select_statement = session.execute.await_args_list[0].args[0]
    dialect = postgresql.dialect()  # type: ignore[no-untyped-call]
    select_sql = str(select_statement.compile(dialect=dialect))

    assert "documents.status" in select_sql
    assert "documents.updated_at" in select_sql
    assert "documents.processing_token" in select_sql
    assert "FOR UPDATE SKIP LOCKED" in select_sql

    for (document_id, processing_token), call in zip(
        stale_documents,
        session.execute.await_args_list[1:],
        strict=True,
    ):
        statement = call.args[0]
        dialect = postgresql.dialect()  # type: ignore[no-untyped-call]
        statement_sql = str(statement.compile(dialect=dialect))

        assert "IS NOT DISTINCT FROM" in statement_sql
        assert "RETURNING documents.id" in statement_sql

        params = statement.compile().params

        assert params["status"] == DocumentStatus.FAILED
        assert params["processing_token"] is None
        assert params["failure_reason"] is not None
        assert params["updated_at"] is not None

        assert document_id in params.values()
        assert processing_token in params.values()


async def test_recover_stale_pending_documents_skips_changed_token(
    session: MagicMock,
) -> None:
    document_id = uuid.uuid4()
    stale_token = uuid.uuid4()

    select_result = MagicMock()
    select_result.all.return_value = [(document_id, stale_token)]

    update_result = MagicMock()
    update_result.scalar_one_or_none.return_value = None

    session.execute.side_effect = [select_result, update_result]

    count = await document_service.recover_stale_pending_documents(
        cast(AsyncSession, session),
        timeout_seconds=300,
    )

    assert count == 0

    assert session.execute.await_count == 2
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()

    update_statement = session.execute.await_args_list[1].args[0]

    dialect = postgresql.dialect()  # type: ignore[no-untyped-call]
    update_sql = str(update_statement.compile(dialect=dialect))

    assert "IS NOT DISTINCT FROM" in update_sql

    params = update_statement.compile().params

    assert document_id in params.values()
    assert stale_token in params.values()


@pytest.mark.parametrize("failure_at", ["execute", "commit"])
async def test_recover_stale_pending_documents_rolls_back_on_error(
    session: MagicMock,
    failure_at: str,
) -> None:
    if failure_at == "execute":
        session.execute.side_effect = RuntimeError("Database error")
    else:
        result = MagicMock()
        result.scalars.return_value.all.return_value = [uuid.uuid4()]
        session.execute.return_value = result
        session.commit.side_effect = RuntimeError("Commit error")

    expected_error = "Database error" if failure_at == "execute" else "Commit error"

    with pytest.raises(RuntimeError, match=expected_error):
        await document_service.recover_stale_pending_documents(
            cast(AsyncSession, session),
            timeout_seconds=300,
        )

    session.rollback.assert_awaited_once()

    if failure_at == "execute":
        session.commit.assert_not_awaited()
    else:
        session.commit.assert_awaited_once()


async def test_process_document_handles_deletion_during_pgvector_ingestion(
    monkeypatch: pytest.MonkeyPatch,
    storage: StorageBackend,
) -> None:
    document = Document(
        id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        filename="report.txt",
        file_path="documents/report.txt",
        status=DocumentStatus.PENDING,
    )
    await storage.save(document.file_path, b"Searchable document content for embedding.")

    worker_session = make_session()
    worker_session.execute = AsyncMock(return_value=make_claim_result(document))
    worker_ctx = MagicMock()
    worker_ctx.__aenter__ = AsyncMock(return_value=worker_session)
    worker_ctx.__aexit__ = AsyncMock(return_value=None)

    ai_db_session = make_session()
    missing_doc_result = MagicMock()
    missing_doc_result.scalar_one_or_none.return_value = None
    ai_db_session.execute = AsyncMock(return_value=missing_doc_result)
    ai_db_session.add_all = MagicMock()
    ai_begin_ctx = MagicMock()
    ai_begin_ctx.__aenter__ = AsyncMock(return_value=None)
    ai_begin_ctx.__aexit__ = AsyncMock(return_value=None)
    ai_db_session.begin = MagicMock(return_value=ai_begin_ctx)

    ai_session_ctx = MagicMock()
    ai_session_ctx.__aenter__ = AsyncMock(return_value=ai_db_session)
    ai_session_ctx.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr(
        document_service,
        "SessionLocal",
        MagicMock(return_value=worker_ctx),
    )

    embedder = BatchedEmbeddingService(
        DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS)
    )
    ai_service = PgVectorAIService(
        session_factory=MagicMock(return_value=ai_session_ctx),
        embedder=embedder,
    )

    await document_service.process_document(document.id, ai_service, storage)

    # Existence check ran inside PgVectorAIService, no chunks inserted, no final status update.
    ai_db_session.execute.assert_awaited_once()
    ai_db_session.add_all.assert_not_called()
    worker_session.execute.assert_awaited_once()
    worker_session.commit.assert_awaited_once()
    worker_session.rollback.assert_not_awaited()

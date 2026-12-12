import asyncio
import hashlib
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from io import BytesIO
from pathlib import Path
from typing import Any, NoReturn, cast
from unittest.mock import AsyncMock

import pytest
from httpx import AsyncClient
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.api.deps import get_ai_service, get_storage
from app.core.config import settings
from app.core.errors import ConflictError
from app.main import app
from app.models.document import Document, DocumentStatus
from app.models.user import User
from app.services.ai import AIService
from app.services.auth import create_auth_session
from app.services.document import (
    MAX_FILE_SIZE,
    recover_stale_pending_documents,
    retry_document,
)
from app.services.storage import LocalStorage
from tests.fakes.storage import FakeStorage
from tests.integration.factories import PASSWORD, create_user, create_workspace


@pytest.fixture
def storage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> LocalStorage:
    local_storage = LocalStorage(tmp_path)

    monkeypatch.setitem(
        app.dependency_overrides,
        get_storage,
        lambda: local_storage,
    )

    return local_storage


@pytest.fixture
def worker_session(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The worker gets its own session on the connection holding this test's outer transaction.
    factory = async_sessionmaker(
        db_session.bind,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    monkeypatch.setattr("app.services.document.SessionLocal", factory)


@pytest.mark.usefixtures("worker_session")
async def test_upload_and_retry_rate_limits_are_independent(
    client: AsyncClient,
    db_session: AsyncSession,
    fake_storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "document_upload_rate_limit", 1)
    monkeypatch.setattr(settings, "document_retry_rate_limit", 1)
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    tokens = await create_auth_session(db_session, user)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    retryable = [
        Document(
            workspace_id=workspace.id,
            filename=f"{name}.txt",
            file_path=f"documents/{name}.txt",
            status=DocumentStatus.FAILED,
        )
        for name in ("first", "second")
    ]
    db_session.add_all(retryable)
    await db_session.commit()
    first_id, second_id = (document.id for document in retryable)
    for document in retryable:
        await fake_storage.save(document.file_path, b"Retry document")

    path = f"/api/v1/workspaces/{workspace.id}/documents"
    for filename, expected in (("original.txt", 201), ("blocked.txt", 429)):
        response = await client.post(
            path, headers=headers, files={"file": (filename, b"Test document", "text/plain")}
        )
        assert response.status_code == expected
    assert response.json() == {"detail": "Too many requests. Try again later."}
    assert len(fake_storage.files) == 3
    assert (
        await db_session.scalar(select(Document.id).where(Document.filename == "blocked.txt"))
        is None
    )

    for document_id, expected in ((first_id, 202), (second_id, 429)):
        response = await client.post(f"/api/v1/documents/{document_id}/retry", headers=headers)
        assert response.status_code == expected
    assert response.json() == {"detail": "Too many requests. Try again later."}
    assert (
        await db_session.scalar(select(Document.status).where(Document.id == second_id))
        == DocumentStatus.FAILED
    )


async def test_upload_stops_reading_oversized_request(client: AsyncClient) -> None:
    reached_end = False

    async def body() -> AsyncIterator[bytes]:
        nonlocal reached_end

        yield (
            b"--upload-test\r\n"
            b'Content-Disposition: form-data; name="file"; filename="large.txt"\r\n'
            b"Content-Type: text/plain\r\n\r\n"
        )

        chunk = b"x" * (1024 * 1024)
        for _ in range(12):
            yield chunk

        reached_end = True
        yield b"\r\n--upload-test--\r\n"

    request = client.build_request(
        "POST",
        f"/api/v1/workspaces/{uuid.uuid4()}/documents",
        headers={"Content-Type": "multipart/form-data; boundary=upload-test"},
        content=body(),
    )

    assert "content-length" not in request.headers

    response = await client.send(request)

    assert response.status_code == 413
    assert response.json() == {"detail": HTTPStatus.REQUEST_ENTITY_TOO_LARGE.phrase}
    assert not reached_end


@pytest.mark.usefixtures("worker_session")
async def test_upload_filename_length_boundary(
    client: AsyncClient, db_session: AsyncSession, storage: LocalStorage
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    login = await client.post("/api/v1/login", data={"username": user.email, "password": PASSWORD})
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    path = f"/api/v1/workspaces/{workspace.id}/documents"

    rejected = await client.post(
        path,
        headers=headers,
        files={"file": ("x" * 252 + ".txt", b"Example document", "text/plain")},
    )
    assert rejected.status_code == 422
    assert rejected.json() == {"detail": "Filename must not exceed 255 characters"}
    assert (
        await db_session.scalar(select(Document.id).where(Document.workspace_id == workspace.id))
        is None
    )
    assert not storage.get_path("documents").exists()

    filename = "x" * 251 + ".txt"
    accepted = await client.post(
        path, headers=headers, files={"file": (filename, b"Example document", "text/plain")}
    )
    assert accepted.status_code == 201
    assert accepted.json()["filename"] == filename
    document = await db_session.get(Document, uuid.UUID(accepted.json()["id"]))
    assert document is not None
    assert document.filename == filename
    assert document.file_path.endswith(".txt")


@pytest.mark.usefixtures("worker_session")
@pytest.mark.parametrize("file_size", [None, MAX_FILE_SIZE], ids=["small", "exact-limit"])
async def test_upload_document(
    client: AsyncClient,
    db_session: AsyncSession,
    storage: LocalStorage,
    monkeypatch: pytest.MonkeyPatch,
    file_size: int | None,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {access_token}"}

    ai_service_mock = AsyncMock()

    def override_ai_service() -> AIService:
        return cast(AIService, ai_service_mock)

    overrides: dict[Callable[..., Any], Callable[..., Any]] = {
        **app.dependency_overrides,
        get_ai_service: override_ai_service,
    }
    monkeypatch.setattr(app, "dependency_overrides", overrides)

    content = b"Test document" if file_size is None else b"x" * file_size
    response = await client.post(
        f"/api/v1/workspaces/{workspace.id}/documents",
        headers=headers,
        files={"file": ("report.txt", BytesIO(content), "text/plain")},
    )

    assert response.status_code == 201

    body = response.json()

    result = await db_session.execute(select(Document).where(Document.id == uuid.UUID(body["id"])))
    document = result.scalar_one()

    assert document.file_path.startswith("documents/")
    assert not Path(document.file_path).is_absolute()
    assert document.file_size_bytes == len(content)
    assert document.sha256_hash == hashlib.sha256(content).hexdigest()

    assert await storage.exists(document.file_path)
    assert await storage.read(document.file_path) == content

    assert body["workspace_id"] == str(workspace.id)
    assert body["filename"] == "report.txt"
    assert body["status"] == DocumentStatus.PENDING.value
    assert body["failure_reason"] is None
    assert document.status == DocumentStatus.PROCESSED
    assert document.failure_reason is None
    assert "id" in body
    assert "created_at" in body
    assert "updated_at" in body
    assert "file_path" not in body

    ai_service_mock.ingest_document.assert_awaited_once()

    call_kwargs = ai_service_mock.ingest_document.await_args.kwargs

    assert call_kwargs["document_id"] == document.id
    assert call_kwargs["workspace_id"] == workspace.id
    assert call_kwargs["filename"] == document.filename
    assert call_kwargs["file_path"].name == "document.txt"
    assert not call_kwargs["file_path"].exists()


@pytest.mark.usefixtures("worker_session")
async def test_reuploading_identical_file_creates_separate_documents(
    client: AsyncClient, db_session: AsyncSession, storage: LocalStorage
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    login = await client.post("/api/v1/login", data={"username": user.email, "password": PASSWORD})
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    path = f"/api/v1/workspaces/{workspace.id}/documents"
    content = b"Identical document content"

    for _ in range(2):
        upload = await client.post(
            path, headers=headers, files={"file": ("report.txt", content, "text/plain")}
        )
        assert upload.status_code == 201

    result = await db_session.scalars(select(Document).where(Document.workspace_id == workspace.id))
    documents = result.all()
    assert len(documents) == 2
    assert {document.sha256_hash for document in documents} == {hashlib.sha256(content).hexdigest()}
    assert len({document.file_path for document in documents}) == 2
    for document in documents:
        assert await storage.exists(document.file_path)


@pytest.mark.usefixtures("worker_session")
async def test_upload_document_ingestion_error_and_retry(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    storage: LocalStorage,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]

    ai_service_mock = AsyncMock()
    ai_service_mock.ingest_document.side_effect = RuntimeError("Ingestion failed")

    def override_ai_service() -> AIService:
        return cast(AIService, ai_service_mock)

    overrides: dict[Callable[..., Any], Callable[..., Any]] = {
        **app.dependency_overrides,
        get_ai_service: override_ai_service,
    }
    monkeypatch.setattr(app, "dependency_overrides", overrides)

    headers = {"Authorization": f"Bearer {access_token}"}
    documents_url = f"/api/v1/workspaces/{workspace.id}/documents"
    response = await client.post(
        documents_url,
        headers=headers,
        files={"file": ("report.txt", b"Test document", "text/plain")},
    )
    assert response.status_code == 201
    assert response.json()["status"] == DocumentStatus.PENDING.value

    result = await db_session.execute(select(Document).where(Document.workspace_id == workspace.id))
    document = result.scalar_one()

    assert document.status == DocumentStatus.FAILED

    assert document.file_path.startswith("documents/")
    assert not Path(document.file_path).is_absolute()
    assert document.failure_reason == "Document processing failed"

    assert await storage.exists(document.file_path)
    assert await storage.read(document.file_path) == b"Test document"

    ai_service_mock.ingest_document.assert_awaited_once()

    call_kwargs = ai_service_mock.ingest_document.await_args.kwargs

    assert call_kwargs["document_id"] == document.id
    assert call_kwargs["workspace_id"] == workspace.id
    assert call_kwargs["filename"] == document.filename
    assert call_kwargs["file_path"].name == "document.txt"
    assert not call_kwargs["file_path"].exists()

    listed = await client.get(documents_url, headers=headers)
    assert listed.status_code == 200
    assert listed.json()["items"][0]["failure_reason"] == "Document processing failed"

    retry_temp_paths: list[Path] = []

    async def verify_retry_ingestion(**kwargs: Any) -> None:
        temp_path = kwargs["file_path"]

        assert temp_path.is_file()
        assert temp_path.read_bytes() == b"Test document"
        assert kwargs["document_id"] == document.id
        assert kwargs["workspace_id"] == workspace.id
        assert kwargs["filename"] == document.filename

        retry_temp_paths.append(temp_path)

    ai_service_mock.ingest_document.side_effect = verify_retry_ingestion
    retry_url = f"/api/v1/documents/{document.id}/retry"
    retry = await client.post(retry_url, headers=headers)
    assert ai_service_mock.ingest_document.await_count == 2

    assert len(retry_temp_paths) == 1
    assert retry_temp_paths[0] != call_kwargs["file_path"]
    assert not retry_temp_paths[0].exists()

    assert await storage.exists(document.file_path)
    assert retry.status_code == 202
    assert retry.json()["id"] == str(document.id)
    assert retry.json()["status"] == DocumentStatus.PENDING.value
    assert retry.json()["failure_reason"] is None

    await db_session.refresh(document)
    listed = await client.get(documents_url, headers=headers)
    assert listed.status_code == 200
    assert listed.json()["items"][0]["status"] == DocumentStatus.PROCESSED.value
    assert listed.json()["items"][0]["failure_reason"] is None
    assert ai_service_mock.ingest_document.await_count == 2


@pytest.mark.parametrize(
    ("document_status", "owned", "expected_status"),
    [
        (None, True, 404),
        (DocumentStatus.FAILED, False, 404),
        (DocumentStatus.PENDING, True, 409),
        (DocumentStatus.PROCESSED, True, 409),
    ],
)
async def test_retry_document_rejected(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    document_status: DocumentStatus | None,
    owned: bool,
    expected_status: int,
) -> None:
    user = await create_user(db_session)
    document_id = uuid.uuid4()
    if document_status is not None:
        owner = (
            user
            if owned
            else await create_user(db_session, email="owner@example.com", username="owner")
        )
        workspace = await create_workspace(db_session, owner_id=owner.id)
        db_session.add(
            Document(
                id=document_id,
                workspace_id=workspace.id,
                filename="report.txt",
                file_path="report.txt",
                status=document_status,
            )
        )
        await db_session.commit()

    worker = AsyncMock()
    monkeypatch.setattr("app.api.v1.endpoints.documents.process_document", worker)
    login = await client.post("/api/v1/login", data={"username": user.email, "password": PASSWORD})
    response = await client.post(
        f"/api/v1/documents/{document_id}/retry",
        headers={"Authorization": f"Bearer {login.json()['access_token']}"},
    )
    assert response.status_code == expected_status
    worker.assert_not_awaited()


async def test_concurrent_retries_only_accept_one_request(engine: AsyncEngine) -> None:
    factory = async_sessionmaker(engine, expire_on_commit=False)
    suffix = uuid.uuid4().hex[:12]
    async with factory() as session:
        user = await create_user(
            session, email=f"retry-{suffix}@example.com", username=f"retry_{suffix}"
        )
        user_id = user.id

    try:
        async with factory() as session:
            workspace = await create_workspace(session, owner_id=user_id)
            document = Document(
                workspace_id=workspace.id,
                filename="report.txt",
                file_path="report.txt",
                status=DocumentStatus.FAILED,
                failure_reason="Previous failure",
            )
            session.add(document)
            await session.commit()
            document_id = document.id

        async def attempt_retry() -> DocumentStatus:
            async with factory() as session:
                result = await retry_document(session, document_id, user_id)
                return result.status

        outcomes = await asyncio.gather(attempt_retry(), attempt_retry(), return_exceptions=True)
        assert outcomes.count(DocumentStatus.PENDING) == 1
        assert sum(isinstance(outcome, ConflictError) for outcome in outcomes) == 1
    finally:
        async with factory.begin() as session:
            await session.execute(delete(User).where(User.id == user_id))


async def test_upload_document_refresh_error(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    storage: LocalStorage,
) -> None:
    rollback_mock = AsyncMock(wraps=db_session.rollback)
    monkeypatch.setattr(db_session, "rollback", rollback_mock)

    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    workspace_id = workspace.id
    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]

    refresh_mock = AsyncMock(side_effect=RuntimeError("Database refresh failed"))
    monkeypatch.setattr(db_session, "refresh", refresh_mock)

    with pytest.raises(RuntimeError, match="Database refresh failed"):
        await client.post(
            f"/api/v1/workspaces/{workspace_id}/documents",
            headers={"Authorization": f"Bearer {access_token}"},
            files={"file": ("test.txt", b"test content", "text/plain")},
        )

    result = await db_session.execute(select(Document).where(Document.workspace_id == workspace_id))

    assert result.scalar_one_or_none() is None

    documents_dir = storage.get_path("documents")
    assert not documents_dir.exists() or not any(documents_dir.iterdir())

    rollback_mock.assert_awaited_once()
    refresh_mock.assert_awaited_once()


async def test_upload_document_unsupported_format(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {access_token}"}

    response = await client.post(
        f"/api/v1/workspaces/{workspace.id}/documents",
        headers=headers,
        files={"file": ("image.png", BytesIO(b"Fake image"), "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Unsupported file format. Allowed formats: DOCX, MD, PDF, TXT"
    )


async def test_upload_document_workspace_not_found(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {access_token}"}

    response = await client.post(
        f"/api/v1/workspaces/{uuid.uuid4()}/documents",
        headers=headers,
        files={"file": ("report.txt", BytesIO(b"Test document"), "text/plain")},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Workspace not found"


async def test_upload_document_file_too_large(
    client: AsyncClient,
    db_session: AsyncSession,
    storage: LocalStorage,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    workspace_id = workspace.id

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {access_token}"}

    large_content = b"x" * (MAX_FILE_SIZE + 1)

    response = await client.post(
        f"/api/v1/workspaces/{workspace_id}/documents",
        headers=headers,
        files={"file": ("large.txt", BytesIO(large_content), "text/plain")},
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "File size exceeds the maximum allowed size of 10 MB"

    result = await db_session.execute(select(Document).where(Document.workspace_id == workspace_id))
    assert result.scalar_one_or_none() is None

    documents_dir = storage.get_path("documents")
    assert not documents_dir.exists() or not any(documents_dir.iterdir())


@pytest.mark.parametrize(
    ("filename", "content", "media_type", "detail"),
    [
        ("empty.txt", b"", "text/plain", "Document is empty"),
        (
            "broken.pdf",
            b"%PDF-1.7\nbroken",
            "application/pdf",
            "Document is corrupted or not a valid PDF",
        ),
        (
            "broken.docx",
            b"PK\x03\x04broken",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "Document is corrupted or not a valid DOCX",
        ),
    ],
    ids=["zero-bytes", "corrupted-pdf", "corrupted-docx"],
)
async def test_upload_document_rejects_invalid_content(
    client: AsyncClient,
    db_session: AsyncSession,
    storage: LocalStorage,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    content: bytes,
    media_type: str,
    detail: str,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    login = await client.post("/api/v1/login", data={"username": user.email, "password": PASSWORD})
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    process_document = AsyncMock()
    monkeypatch.setattr("app.api.v1.endpoints.documents.process_document", process_document)

    response = await client.post(
        f"/api/v1/workspaces/{workspace.id}/documents",
        headers=headers,
        files={"file": (filename, content, media_type)},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": detail}
    assert (
        await db_session.scalar(select(Document).where(Document.workspace_id == workspace.id))
        is None
    )
    assert not storage.get_path("documents").exists()
    process_document.assert_not_awaited()


@pytest.mark.usefixtures("worker_session")
async def test_list_documents(
    client: AsyncClient,
    db_session: AsyncSession,
    storage: LocalStorage,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    workspace_id = workspace.id
    other_workspace = await create_workspace(db_session, owner_id=user.id, name="Other workspace")
    db_session.add(
        Document(
            workspace_id=other_workspace.id,
            filename="another.txt",
            file_path="documents/another.txt",
        )
    )
    await db_session.commit()

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {access_token}"}

    upload_response = await client.post(
        f"/api/v1/workspaces/{workspace_id}/documents",
        headers=headers,
        files={"file": ("report.txt", BytesIO(b"Test document"), "text/plain")},
    )
    assert upload_response.status_code == 201

    response = await client.get(
        f"/api/v1/workspaces/{workspace_id}/documents",
        headers=headers,
    )

    assert response.status_code == 200
    body = response.json()

    assert body["total"] == 1
    assert body["limit"] == 50
    assert body["offset"] == 0
    items = body["items"]
    assert len(items) == 1
    assert items[0]["filename"] == "report.txt"
    assert items[0]["workspace_id"] == str(workspace_id)
    assert items[0]["status"] == DocumentStatus.PROCESSED.value

    document_id = uuid.UUID(items[0]["id"])
    result = await db_session.execute(select(Document).where(Document.id == document_id))
    document = result.scalar_one()

    assert await storage.exists(document.file_path)
    assert await storage.read(document.file_path) == b"Test document"

    path = f"/api/v1/workspaces/{workspace_id}/documents"
    for offset in (1, 2**63):
        empty_page = await client.get(path, headers=headers, params={"limit": 1, "offset": offset})
        assert empty_page.status_code == 200
        assert empty_page.json() == {"items": [], "total": 1, "limit": 1, "offset": offset}


async def test_document_filters_and_sort_apply_before_pagination(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    other_workspace = await create_workspace(db_session, owner_id=user.id, name="Other workspace")
    db_session.add_all(
        [
            Document(workspace_id=workspace_id, filename=filename, file_path=key, status=status)
            for workspace_id, filename, key, status in (
                (workspace.id, "report-z.pdf", "documents/z.pdf", DocumentStatus.PROCESSED),
                (workspace.id, "report-a.PDF", "documents/opaque-key", DocumentStatus.PROCESSED),
                (workspace.id, "report-b.pdf", "documents/b.pdf", DocumentStatus.FAILED),
                (workspace.id, "report-c.txt", "documents/c.txt", DocumentStatus.PROCESSED),
                (workspace.id, "notes.pdf", "documents/notes.pdf", DocumentStatus.PROCESSED),
                (other_workspace.id, "report-d.pdf", "documents/d.pdf", DocumentStatus.PROCESSED),
            )
        ]
    )
    await db_session.commit()
    login = await client.post("/api/v1/login", data={"username": user.email, "password": PASSWORD})
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    path = f"/api/v1/workspaces/{workspace.id}/documents"
    filters: dict[str, str | int] = {
        "search": "REPORT",
        "status": "processed",
        "format": "pdf",
        "sort_by": "filename",
        "limit": 1,
    }

    for direction, offset, filenames in (
        ("asc", 0, ["report-a.PDF"]),
        ("desc", 0, ["report-z.pdf"]),
        ("asc", 1, ["report-z.pdf"]),
        ("asc", 2, []),
    ):
        response = await client.get(
            path, headers=headers, params={**filters, "sort_order": direction, "offset": offset}
        )

        assert response.status_code == 200
        page = response.json()
        assert [item["filename"] for item in page["items"]] == filenames
        assert (page["total"], page["limit"], page["offset"]) == (2, 1, offset)

    for invalid in (
        {"status": "done"},
        {"format": "exe"},
        {"sort_by": "name"},
        {"sort_order": "up"},
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
    ):
        response = await client.get(path, headers=headers, params=invalid)
        assert response.status_code == 422


async def test_list_documents_filtering_pagination_and_sorting(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    documents = [
        Document(
            workspace_id=workspace.id,
            filename="Alpha.txt",
            file_path="documents/alpha.txt",
            status=DocumentStatus.PENDING,
        ),
        Document(
            workspace_id=workspace.id,
            filename="Alpine.pdf",
            file_path="documents/alpine.pdf",
            status=DocumentStatus.PROCESSED,
        ),
        Document(
            workspace_id=workspace.id,
            filename="Beta.docx",
            file_path="documents/beta.docx",
            status=DocumentStatus.FAILED,
        ),
        Document(
            workspace_id=workspace.id,
            filename="Gamma.md",
            file_path="documents/gamma.md",
            status=DocumentStatus.PROCESSED,
        ),
        Document(
            workspace_id=workspace.id,
            filename="Report.txt",
            file_path="documents/report.txt",
            status=DocumentStatus.FAILED,
        ),
    ]

    db_session.add_all(documents)
    await db_session.commit()

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    url = f"/api/v1/workspaces/{workspace.id}/documents"

    response = await client.get(url, headers=headers, params={"search": "Al"})

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 2
    assert data["limit"] == 50
    assert data["offset"] == 0
    assert {item["filename"] for item in data["items"]} == {
        "Alpha.txt",
        "Alpine.pdf",
    }

    response = await client.get(
        url,
        headers=headers,
        params={"status": "failed"},
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 2
    assert {item["filename"] for item in data["items"]} == {
        "Beta.docx",
        "Report.txt",
    }

    response = await client.get(
        url,
        headers=headers,
        params={"format": "txt"},
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 2
    assert {item["filename"] for item in data["items"]} == {
        "Alpha.txt",
        "Report.txt",
    }

    response = await client.get(
        url,
        headers=headers,
        params={"search": "Al", "format": "pdf"},
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 1
    assert len(data["items"]) == 1
    assert data["items"][0]["filename"] == "Alpine.pdf"

    response = await client.get(
        url,
        headers=headers,
        params={
            "sort_by": "filename",
            "sort_order": "asc",
            "offset": 0,
            "limit": 2,
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 5
    assert data["limit"] == 2
    assert data["offset"] == 0

    assert [item["filename"] for item in data["items"]] == [
        "Alpha.txt",
        "Alpine.pdf",
    ]

    response = await client.get(
        url,
        headers=headers,
        params={
            "sort_by": "filename",
            "sort_order": "asc",
            "offset": 2,
            "limit": 2,
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 5
    assert [item["filename"] for item in data["items"]] == [
        "Beta.docx",
        "Gamma.md",
    ]

    response = await client.get(
        url,
        headers=headers,
        params={
            "sort_by": "filename",
            "sort_order": "desc",
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 5
    assert data["limit"] == 50
    assert data["offset"] == 0
    assert [item["filename"] for item in data["items"]] == [
        "Report.txt",
        "Gamma.md",
        "Beta.docx",
        "Alpine.pdf",
        "Alpha.txt",
    ]


@pytest.mark.parametrize(
    "params",
    [
        {"offset": -1},
        {"limit": 0},
        {"limit": 101},
        {"status": "unknown"},
        {"format": "exe"},
        {"sort_by": "invalid"},
        {"sort_order": "invalid"},
    ],
)
async def test_list_documents_rejects_invalid_query_params(
    client: AsyncClient,
    db_session: AsyncSession,
    params: dict[str, Any],
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    response = await client.get(
        f"/api/v1/workspaces/{workspace.id}/documents",
        headers=headers,
        params=params,
    )

    assert response.status_code == 422


async def test_list_documents_respects_workspace_ownership(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    owner = await create_user(db_session)
    other = await create_user(
        db_session,
        email="other@example.com",
        username="other",
    )

    workspace = await create_workspace(db_session, owner_id=owner.id)

    document = Document(
        workspace_id=workspace.id,
        filename="private.txt",
        file_path="documents/private.txt",
        status=DocumentStatus.PROCESSED,
    )

    db_session.add(document)
    await db_session.commit()

    login = await client.post(
        "/api/v1/login",
        data={"username": other.email, "password": PASSWORD},
    )
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    response = await client.get(
        f"/api/v1/workspaces/{workspace.id}/documents",
        headers=headers,
        params={"search": "private", "status": "processed"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Workspace not found"}


async def test_list_documents_database_error(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]

    async def failing_execute(*args: Any, **kwargs: Any) -> NoReturn:
        raise RuntimeError("Database query failed")

    monkeypatch.setattr(db_session, "execute", failing_execute)

    with pytest.raises(RuntimeError, match="Database query failed"):
        await client.get(
            f"/api/v1/workspaces/{workspace.id}/documents",
            headers={"Authorization": f"Bearer {access_token}"},
        )


@pytest.mark.usefixtures("worker_session")
async def test_delete_document(
    client: AsyncClient,
    db_session: AsyncSession,
    storage: LocalStorage,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    workspace_id = workspace.id

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {access_token}"}

    upload_response = await client.post(
        f"/api/v1/workspaces/{workspace_id}/documents",
        headers=headers,
        files={"file": ("report.txt", BytesIO(b"Test document"), "text/plain")},
    )
    assert upload_response.status_code == 201

    document_id = uuid.UUID(upload_response.json()["id"])

    result = await db_session.execute(select(Document).where(Document.id == document_id))
    document = result.scalar_one()

    storage_key = document.file_path

    assert storage_key.startswith("documents/")
    assert not Path(storage_key).is_absolute()
    assert await storage.exists(storage_key)
    assert await storage.read(storage_key) == b"Test document"

    response = await client.delete(
        f"/api/v1/documents/{document_id}",
        headers=headers,
    )

    assert response.status_code == 204
    assert not await storage.exists(storage_key)

    result = await db_session.execute(select(Document).where(Document.id == document_id))
    assert result.scalar_one_or_none() is None


async def test_delete_document_not_found(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {access_token}"}

    document_id = uuid.uuid4()

    response = await client.delete(
        f"/api/v1/documents/{document_id}",
        headers=headers,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found"


@pytest.mark.usefixtures("worker_session")
async def test_delete_document_from_another_users_workspace(
    client: AsyncClient,
    db_session: AsyncSession,
    storage: LocalStorage,
) -> None:
    owner = await create_user(db_session)
    other_user = await create_user(
        db_session,
        email="other@example.com",
        username="otheruser",
    )
    workspace = await create_workspace(
        db_session,
        owner_id=owner.id,
    )
    workspace_id = workspace.id

    login = await client.post(
        "/api/v1/login",
        data={"username": owner.email, "password": PASSWORD},
    )
    token = login.json()["access_token"]

    upload = await client.post(
        f"/api/v1/workspaces/{workspace_id}/documents",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("test.txt", b"test content", "text/plain")},
    )
    assert upload.status_code == 201

    document_id = uuid.UUID(upload.json()["id"])

    result = await db_session.execute(select(Document).where(Document.id == document_id))
    document = result.scalar_one()
    storage_key = document.file_path

    assert await storage.exists(storage_key)

    other_login = await client.post(
        "/api/v1/login",
        data={"username": other_user.email, "password": PASSWORD},
    )
    other_token = other_login.json()["access_token"]

    response = await client.delete(
        f"/api/v1/documents/{document_id}",
        headers={"Authorization": f"Bearer {other_token}"},
    )

    assert response.status_code == 404

    result = await db_session.execute(select(Document).where(Document.id == document_id))
    assert result.scalar_one_or_none() is not None

    assert await storage.exists(storage_key)


async def test_upload_document_commit_error(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    storage: LocalStorage,
) -> None:
    rollback_mock = AsyncMock(wraps=db_session.rollback)
    monkeypatch.setattr(db_session, "rollback", rollback_mock)

    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    workspace_id = workspace.id

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]

    commit = db_session.commit
    save = AsyncMock(wraps=storage.save)
    monkeypatch.setattr(storage, "save", save)
    attempts = 0

    async def failing_commit() -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await commit()  # Persist the rate-limit counter before failing the document write.
            return
        raise RuntimeError("Database commit failed")

    monkeypatch.setattr(db_session, "commit", failing_commit)

    with pytest.raises(RuntimeError, match="Database commit failed"):
        await client.post(
            f"/api/v1/workspaces/{workspace_id}/documents",
            headers={"Authorization": f"Bearer {access_token}"},
            files={"file": ("test.txt", b"test content", "text/plain")},
        )

    result = await db_session.execute(select(Document).where(Document.workspace_id == workspace_id))
    assert result.scalar_one_or_none() is None

    documents_dir = storage.get_path("documents")
    assert not documents_dir.exists() or not any(documents_dir.iterdir())

    save.assert_awaited_once()
    rollback_mock.assert_awaited_once()


@pytest.mark.usefixtures("worker_session")
async def test_delete_document_commit_error(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    storage: LocalStorage,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    workspace_id = workspace.id

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {access_token}"}

    original_content = b"Test document"

    upload_response = await client.post(
        f"/api/v1/workspaces/{workspace_id}/documents",
        headers=headers,
        files={"file": ("report.txt", BytesIO(original_content), "text/plain")},
    )
    assert upload_response.status_code == 201

    document_id = uuid.UUID(upload_response.json()["id"])

    result = await db_session.execute(select(Document).where(Document.id == document_id))
    document = result.scalar_one()
    storage_key = document.file_path

    assert await storage.exists(storage_key)
    assert await storage.read(storage_key) == original_content

    rollback_mock = AsyncMock(wraps=db_session.rollback)
    monkeypatch.setattr(db_session, "rollback", rollback_mock)

    async def failing_commit() -> NoReturn:
        raise RuntimeError("Database commit failed")

    monkeypatch.setattr(db_session, "commit", failing_commit)

    with pytest.raises(RuntimeError, match="Database commit failed"):
        await client.delete(
            f"/api/v1/documents/{document_id}",
            headers=headers,
        )

    assert await storage.exists(storage_key)
    assert await storage.read(storage_key) == original_content

    rollback_mock.assert_awaited_once()

    result = await db_session.execute(select(Document).where(Document.id == document_id))
    assert result.scalar_one_or_none() is not None


async def test_upload_document_storage_error(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    storage: LocalStorage,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    workspace_id = workspace.id

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]

    async def failing_save(key: str, data: bytes) -> None:
        raise OSError("Disk write failed")

    monkeypatch.setattr(storage, "save", failing_save)

    with pytest.raises(OSError, match="Disk write failed"):
        await client.post(
            f"/api/v1/workspaces/{workspace_id}/documents",
            headers={"Authorization": f"Bearer {access_token}"},
            files={"file": ("report.txt", b"Test document", "text/plain")},
        )

    result = await db_session.execute(select(Document).where(Document.workspace_id == workspace_id))
    assert result.scalar_one_or_none() is None

    documents_dir = storage.get_path("documents")
    assert not documents_dir.exists() or not any(documents_dir.iterdir())


async def test_list_documents_empty(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]

    response = await client.get(
        f"/api/v1/workspaces/{workspace.id}/documents",
        headers={"Authorization": f"Bearer {access_token}"},
    )

    assert response.status_code == 200
    assert response.json() == {"items": [], "total": 0, "limit": 50, "offset": 0}


async def test_list_documents_from_another_users_workspace(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    owner = await create_user(db_session)
    other_user = await create_user(
        db_session,
        email="other@example.com",
        username="otheruser",
    )
    workspace = await create_workspace(db_session, owner_id=owner.id)

    login = await client.post(
        "/api/v1/login",
        data={"username": other_user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]

    response = await client.get(
        f"/api/v1/workspaces/{workspace.id}/documents",
        headers={"Authorization": f"Bearer {access_token}"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Workspace not found"


async def test_upload_document_to_another_users_workspace(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    owner = await create_user(db_session)
    other_user = await create_user(
        db_session,
        email="other@example.com",
        username="otheruser",
    )
    workspace = await create_workspace(db_session, owner_id=owner.id)

    login = await client.post(
        "/api/v1/login",
        data={"username": other_user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]

    response = await client.post(
        f"/api/v1/workspaces/{workspace.id}/documents",
        headers={"Authorization": f"Bearer {access_token}"},
        files={"file": ("report.txt", b"Test document", "text/plain")},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Workspace not found"


async def test_delete_document_when_file_missing(
    client: AsyncClient,
    db_session: AsyncSession,
    storage: LocalStorage,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    workspace_id = workspace.id

    storage_key = "documents/missing.txt"

    document = Document(
        workspace_id=workspace_id,
        filename="missing.txt",
        file_path=storage_key,
        status=DocumentStatus.PENDING,
    )
    db_session.add(document)
    await db_session.commit()
    await db_session.refresh(document)

    document_id = document.id

    assert not await storage.exists(storage_key)

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    access_token = login.json()["access_token"]

    response = await client.delete(
        f"/api/v1/documents/{document_id}",
        headers={"Authorization": f"Bearer {access_token}"},
    )

    assert response.status_code == 204

    result = await db_session.execute(select(Document).where(Document.id == document_id))
    assert result.scalar_one_or_none() is None

    assert not await storage.exists(storage_key)


async def test_recover_stale_pending_documents(
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    now = datetime.now(UTC)
    stale_time = now - timedelta(minutes=10)
    fresh_time = now - timedelta(minutes=1)

    stale_document = Document(
        workspace_id=workspace.id,
        filename="stale.txt",
        file_path="documents/stale.txt",
        status=DocumentStatus.PENDING,
        updated_at=stale_time,
    )

    fresh_document = Document(
        workspace_id=workspace.id,
        filename="fresh.txt",
        file_path="documents/fresh.txt",
        status=DocumentStatus.PENDING,
        updated_at=fresh_time,
    )

    processed_document = Document(
        workspace_id=workspace.id,
        filename="processed.txt",
        file_path="documents/processed.txt",
        status=DocumentStatus.PROCESSED,
        updated_at=stale_time,
    )

    failed_document = Document(
        workspace_id=workspace.id,
        filename="failed.txt",
        file_path="documents/failed.txt",
        status=DocumentStatus.FAILED,
        failure_reason="Previous processing error",
        updated_at=stale_time,
    )

    db_session.add_all(
        [
            stale_document,
            fresh_document,
            processed_document,
            failed_document,
        ]
    )
    await db_session.commit()

    recovered_count = await recover_stale_pending_documents(
        db_session,
        timeout_seconds=300,
    )

    assert recovered_count == 1

    result = await db_session.execute(
        select(Document)
        .where(Document.workspace_id == workspace.id)
        .execution_options(populate_existing=True)
    )
    documents = {document.filename: document for document in result.scalars().all()}

    assert documents["stale.txt"].status == DocumentStatus.FAILED

    failure_reason = documents["stale.txt"].failure_reason

    assert failure_reason is not None
    assert "300 seconds" in failure_reason
    assert "retry" in failure_reason.lower()

    assert documents["fresh.txt"].status == DocumentStatus.PENDING

    assert documents["processed.txt"].status == DocumentStatus.PROCESSED

    assert documents["failed.txt"].status == DocumentStatus.FAILED
    assert documents["failed.txt"].failure_reason == "Previous processing error"

    second_recovery_count = await recover_stale_pending_documents(
        db_session,
        timeout_seconds=300,
    )

    assert second_recovery_count == 0


@pytest.mark.parametrize(
    ("filename", "expected_content_type"),
    [
        ("guide.pdf", "application/pdf"),
        (
            "guide.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
        ("guide.txt", "text/plain"),
        ("guide.md", "text/markdown"),
        ("guide\r\nX-Injected: true.txt", "text/plain"),
    ],
)
async def test_get_document_content_streams_bytes_with_safe_headers(
    client: AsyncClient,
    db_session: AsyncSession,
    fake_storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    expected_content_type: str,
) -> None:
    class TrackingStream(BytesIO):
        def __init__(self, content: bytes) -> None:
            super().__init__(content)
            self.read_sizes: list[int] = []

        def read(self, size: int | None = -1) -> bytes:
            self.read_sizes.append(-1 if size is None else size)
            return super().read(size)

    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    content = b"x" * (64 * 1024 * 2 + 17)
    document = Document(
        workspace_id=workspace.id,
        filename=filename,
        file_path=f"documents/{filename}",
        file_size_bytes=len(content),
        status=DocumentStatus.PROCESSED,
    )
    db_session.add(document)
    await db_session.commit()
    await fake_storage.save(document.file_path, content)

    stream = TrackingStream(content)

    async def open_stream(_: str) -> TrackingStream:
        return stream

    monkeypatch.setattr(fake_storage, "open", open_stream)

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    response = await client.get(
        f"/api/v1/workspaces/{workspace.id}/documents/{document.id}/content",
        headers=headers,
    )

    assert response.status_code == 200
    assert response.content == content
    assert response.headers["content-type"].startswith(expected_content_type)
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["content-disposition"].startswith(
        "attachment; filename*=UTF-8''"
    )
    assert "\r" not in response.headers["content-disposition"]
    assert "\n" not in response.headers["content-disposition"]
    if "\r\n" in filename:
        assert "%0D%0A" in response.headers["content-disposition"]
    assert len(stream.read_sizes) == 4
    assert all(size == 64 * 1024 for size in stream.read_sizes)
    assert stream.closed


async def test_get_document_content_requires_authentication(
    client: AsyncClient,
) -> None:
    response = await client.get(
        f"/api/v1/workspaces/{uuid.uuid4()}/documents/{uuid.uuid4()}/content"
    )

    assert response.status_code == 401


async def test_get_document_content_hides_foreign_workspace_documents(
    client: AsyncClient,
    db_session: AsyncSession,
    fake_storage: FakeStorage,
) -> None:
    owner = await create_user(db_session)
    other_user = await create_user(
        db_session,
        email="other@example.com",
        username="otheruser",
    )
    workspace = await create_workspace(db_session, owner_id=owner.id)
    another_workspace = await create_workspace(
        db_session,
        owner_id=owner.id,
        name="Another Workspace",
    )
    document = Document(
        workspace_id=workspace.id,
        filename="private.txt",
        file_path="documents/private.txt",
        status=DocumentStatus.PROCESSED,
    )
    db_session.add(document)
    await db_session.commit()
    await fake_storage.save(document.file_path, b"private content")

    login = await client.post(
        "/api/v1/login",
        data={"username": other_user.email, "password": PASSWORD},
    )
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    response = await client.get(
        f"/api/v1/workspaces/{workspace.id}/documents/{document.id}/content",
        headers=headers,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found"

    owner_login = await client.post(
        "/api/v1/login",
        data={"username": owner.email, "password": PASSWORD},
    )
    owner_headers = {"Authorization": f"Bearer {owner_login.json()['access_token']}"}
    wrong_workspace_response = await client.get(
        f"/api/v1/workspaces/{another_workspace.id}/documents/{document.id}/content",
        headers=owner_headers,
    )
    missing_document_response = await client.get(
        f"/api/v1/workspaces/{workspace.id}/documents/{uuid.uuid4()}/content",
        headers=owner_headers,
    )

    assert wrong_workspace_response.status_code == 404
    assert missing_document_response.status_code == 404


async def test_get_document_content_returns_404_when_file_is_missing(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    document = Document(
        workspace_id=workspace.id,
        filename="missing.txt",
        file_path="documents/missing.txt",
        status=DocumentStatus.PROCESSED,
    )
    db_session.add(document)
    await db_session.commit()

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    response = await client.get(
        f"/api/v1/workspaces/{workspace.id}/documents/{document.id}/content",
        headers=headers,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document content not found"


async def test_get_document_content_rejects_storage_traversal_key(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    document = Document(
        workspace_id=workspace.id,
        filename="secret.txt",
        file_path="../secret.txt",
        status=DocumentStatus.PROCESSED,
    )
    db_session.add(document)
    await db_session.commit()

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    response = await client.get(
        f"/api/v1/workspaces/{workspace.id}/documents/{document.id}/content",
        headers=headers,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document content not found"

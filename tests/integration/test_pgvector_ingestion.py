import uuid
from collections.abc import Callable, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.deps import get_ai_service, get_storage
from app.main import app
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import EMBEDDING_DIMENSIONS, DocumentChunk
from app.services.ai import (
    AIService,
    BatchedEmbeddingService,
    DeterministicEmbeddingProvider,
    EmbeddingServiceError,
    EmbeddingTaskType,
    PgVectorAIService,
    RecursiveTextChunker,
)
from app.services.document import process_document
from app.services.document_errors import DocumentLeaseLostError
from app.services.storage import LocalStorage
from tests.integration.factories import PASSWORD, create_user, create_workspace
from tests.unit.document_builders import build_pdf_bytes


class RecordingEmbeddingProvider:
    """Deterministic 768-d provider that records batches and can simulate failures."""

    def __init__(self) -> None:
        self._delegate = DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS)
        self.batches: list[tuple[list[str], EmbeddingTaskType]] = []
        self.fail_with: Exception | None = None

    async def embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: EmbeddingTaskType = EmbeddingTaskType.RETRIEVAL_DOCUMENT,
    ) -> list[list[float]]:
        if self.fail_with is not None:
            raise self.fail_with
        self.batches.append((list(texts), task_type))
        return await self._delegate.embed_batch(texts, task_type=task_type)


async def _create_document_record(
    session: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    file_path: Path,
    filename: str,
) -> Document:
    doc = Document(
        workspace_id=workspace_id,
        filename=filename,
        file_path=str(file_path),
        status=DocumentStatus.PENDING,
    )
    session.add(doc)
    await session.commit()
    await session.refresh(doc)
    return doc


async def test_pgvector_extension_and_indexes_exist(db_session: AsyncSession) -> None:
    ext = await db_session.scalar(text("SELECT extname FROM pg_extension WHERE extname = 'vector'"))
    assert ext == "vector"

    rows = (
        await db_session.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'document_chunks'")
        )
    ).all()
    indexes = {row[0]: row[1] for row in rows}

    assert "ix_document_chunks_workspace_id" in indexes
    assert "ix_document_chunks_document_id" in indexes
    assert "uq_document_chunks_document_id_chunk_index" in indexes
    assert "ix_document_chunks_embedding_hnsw" in indexes
    assert "USING hnsw" in indexes["ix_document_chunks_embedding_hnsw"]
    assert "vector_cosine_ops" in indexes["ix_document_chunks_embedding_hnsw"]


async def test_ingest_stores_batched_chunks_scoped_to_workspace_and_searches_vectors(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    user = await create_user(db_session)
    ws_a = await create_workspace(db_session, owner_id=user.id, name="Workspace A")
    ws_b = await create_workspace(db_session, owner_id=user.id, name="Workspace B")

    pdf_path = tmp_path / "architecture.pdf"
    pdf_path.write_bytes(
        build_pdf_bytes(
            [
                "Kubernetes cluster autoscaling configuration and node pools.",
                "PostgreSQL pgvector HNSW cosine distance indexing details.",
            ]
        )
    )
    other_path = tmp_path / "secret.txt"
    other_path.write_text("Top secret payroll budget numbers for executives.", encoding="utf-8")

    doc_a = await _create_document_record(
        db_session, workspace_id=ws_a.id, file_path=pdf_path, filename="architecture.pdf"
    )
    doc_b = await _create_document_record(
        db_session, workspace_id=ws_b.id, file_path=other_path, filename="secret.txt"
    )

    provider = RecordingEmbeddingProvider()
    embedder = BatchedEmbeddingService(provider, batch_size=2, dimensions=EMBEDDING_DIMENSIONS)
    service = PgVectorAIService(
        session_factory=worker_session,
        embedder=embedder,
        chunker=RecursiveTextChunker(chunk_size=6, chunk_overlap=0),
    )

    result_a = await service.ingest_document(
        document_id=doc_a.id,
        workspace_id=ws_a.id,
        file_path=pdf_path,
        filename="architecture.pdf",
    )
    await service.ingest_document(
        document_id=doc_b.id,
        workspace_id=ws_b.id,
        file_path=other_path,
        filename="secret.txt",
    )
    doc_a.status = DocumentStatus.PROCESSED
    doc_b.status = DocumentStatus.PROCESSED
    await db_session.commit()

    assert result_a.chunk_count >= 3
    # With batch_size=2 and >=3 chunks on doc_a, multiple batches were sent to the provider.
    assert len(provider.batches) >= 3
    assert all(len(batch) <= 2 for batch, _ in provider.batches)

    stored = (
        await db_session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc_a.id)
            .order_by(DocumentChunk.chunk_index)
        )
    ).all()
    assert len(stored) == result_a.chunk_count
    assert [c.chunk_index for c in stored] == list(range(len(stored)))
    assert all(c.workspace_id == ws_a.id for c in stored)
    assert all(len(c.embedding) == EMBEDDING_DIMENSIONS for c in stored)
    assert stored[0].metadata_json["filename"] == "architecture.pdf"
    assert stored[0].metadata_json["page_number"] == 1
    assert stored[-1].metadata_json["page_number"] == 2

    # Vector search in ws_a finds pgvector chunk on page 2 and never leaks ws_b chunks.
    answer_a = await service.ask_workspace(
        workspace_id=ws_a.id,
        query="pgvector HNSW cosine distance",
    )
    assert len(answer_a.citations) >= 1
    assert answer_a.citations[0].document_id == doc_a.id
    assert answer_a.citations[0].page_number == 2
    assert all(c.document_id == doc_a.id for c in answer_a.citations)

    empty_ws = await create_workspace(db_session, owner_id=user.id, name="Empty")
    empty_answer = await service.ask_workspace(workspace_id=empty_ws.id, query="pgvector")
    assert empty_answer.citations == []


async def test_reingestion_is_idempotent_and_failed_retry_preserves_previous_chunks(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    file_path = tmp_path / "runbook.txt"
    file_path.write_text(
        "Alpha section one.\n\nBeta section two.\n\nGamma section three.\n\nDelta section four.",
        encoding="utf-8",
    )
    doc = await _create_document_record(
        db_session, workspace_id=workspace.id, file_path=file_path, filename="runbook.txt"
    )

    provider = RecordingEmbeddingProvider()
    embedder = BatchedEmbeddingService(provider, batch_size=2, dimensions=EMBEDDING_DIMENSIONS)
    service = PgVectorAIService(
        session_factory=worker_session,
        embedder=embedder,
        chunker=RecursiveTextChunker(chunk_size=5, chunk_overlap=0),
    )

    first = await service.ingest_document(
        document_id=doc.id,
        workspace_id=workspace.id,
        file_path=file_path,
        filename="runbook.txt",
    )
    assert first.chunk_count == 4

    # Re-ingest the same document_id with shorter text (1 chunk): old chunks must be replaced.
    file_path.write_text("New short guide.", encoding="utf-8")
    second = await service.ingest_document(
        document_id=doc.id,
        workspace_id=workspace.id,
        file_path=file_path,
        filename="runbook.txt",
    )
    assert second.chunk_count == 1

    chunks_after_replace = (
        await db_session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc.id))
    ).all()
    assert len(chunks_after_replace) == 1
    assert chunks_after_replace[0].chunk_index == 0
    assert chunks_after_replace[0].content == "New short guide."

    # Simulate embedding provider failure during another re-ingestion: existing chunk stays intact.
    file_path.write_text("Unreachable content when provider is down.", encoding="utf-8")
    provider.fail_with = EmbeddingServiceError("Gemini API unavailable")

    with pytest.raises(EmbeddingServiceError, match="Gemini API unavailable"):
        await service.ingest_document(
            document_id=doc.id,
            workspace_id=workspace.id,
            file_path=file_path,
            filename="runbook.txt",
        )

    chunks_after_failure = (
        await db_session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc.id))
    ).all()
    assert len(chunks_after_failure) == 1
    assert chunks_after_failure[0].content == "New short guide."


async def test_document_upload_and_delete_cascade_chunks_via_api(
    client: AsyncClient,
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    local_storage = LocalStorage(tmp_path)

    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    login = await client.post(
        "/api/v1/login",
        data={"username": user.email, "password": PASSWORD},
    )
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    provider = RecordingEmbeddingProvider()
    embedder = BatchedEmbeddingService(provider, batch_size=4, dimensions=EMBEDDING_DIMENSIONS)

    def override_ai_service() -> AIService:
        return PgVectorAIService(
            session_factory=worker_session,
            embedder=embedder,
            chunker=RecursiveTextChunker(chunk_size=6, chunk_overlap=0),
        )

    overrides: dict[Callable[..., Any], Callable[..., Any]] = {
        **app.dependency_overrides,
        get_ai_service: override_ai_service,
        get_storage: lambda: local_storage,
    }
    monkeypatch.setattr(app, "dependency_overrides", overrides)

    # Upload two documents into the workspace.
    resp_1 = await client.post(
        f"/api/v1/workspaces/{workspace.id}/documents",
        headers=headers,
        files={
            "file": ("doc1.txt", BytesIO(b"First document with multiple words here."), "text/plain")
        },
    )
    resp_2 = await client.post(
        f"/api/v1/workspaces/{workspace.id}/documents",
        headers=headers,
        files={
            "file": (
                "doc2.txt",
                BytesIO(b"Second document stays after first is deleted."),
                "text/plain",
            )
        },
    )
    assert resp_1.status_code == 201
    assert resp_2.status_code == 201

    doc1_id = uuid.UUID(resp_1.json()["id"])
    doc2_id = uuid.UUID(resp_2.json()["id"])

    doc1_chunks = (
        await db_session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc1_id))
    ).all()
    doc2_chunks = (
        await db_session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc2_id))
    ).all()
    assert len(doc1_chunks) >= 1
    assert len(doc2_chunks) >= 1

    # Delete doc1 via API -> ON DELETE CASCADE removes doc1's chunks while keeping doc2's chunks.
    delete_resp = await client.delete(f"/api/v1/documents/{doc1_id}", headers=headers)
    assert delete_resp.status_code == 204

    remaining_doc1 = (
        await db_session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc1_id))
    ).all()
    remaining_doc2 = (
        await db_session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc2_id))
    ).all()
    assert remaining_doc1 == []
    assert len(remaining_doc2) == len(doc2_chunks)


async def test_ingest_rejects_lost_processing_token_without_replacing_chunks(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    file_path = tmp_path / "runbook.txt"
    file_path.write_text(
        "Original section one.\n\nOriginal section two.\n\nOriginal section three.",
        encoding="utf-8",
    )

    doc = await _create_document_record(
        db_session,
        workspace_id=workspace.id,
        file_path=file_path,
        filename="runbook.txt",
    )

    embedder = BatchedEmbeddingService(
        DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS),
        batch_size=2,
        dimensions=EMBEDDING_DIMENSIONS,
    )

    service = PgVectorAIService(
        session_factory=worker_session,
        embedder=embedder,
        chunker=RecursiveTextChunker(chunk_size=5, chunk_overlap=0),
    )

    # Create existing chunks without a processing token.
    await service.ingest_document(
        document_id=doc.id,
        workspace_id=workspace.id,
        file_path=file_path,
        filename="runbook.txt",
    )

    original_chunks = (
        await db_session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc.id)
            .order_by(DocumentChunk.chunk_index)
        )
    ).all()

    original_snapshot = [
        (chunk.chunk_index, chunk.content, chunk.metadata_json) for chunk in original_chunks
    ]

    assert original_snapshot

    # A new worker claims the document with a different token.
    current_token = uuid.uuid4()
    stale_token = uuid.uuid4()

    doc.processing_token = current_token
    await db_session.commit()

    # The old worker attempts to replace the existing chunks.
    file_path.write_text(
        "This stale content must never replace the original chunks.",
        encoding="utf-8",
    )

    with pytest.raises(DocumentLeaseLostError):
        await service.ingest_document(
            document_id=doc.id,
            workspace_id=workspace.id,
            file_path=file_path,
            filename="runbook.txt",
            processing_token=stale_token,
        )

    # Existing chunks must remain unchanged.
    chunks_after = (
        await db_session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc.id)
            .order_by(DocumentChunk.chunk_index)
            .execution_options(populate_existing=True)
        )
    ).all()

    actual_snapshot = [
        (chunk.chunk_index, chunk.content, chunk.metadata_json) for chunk in chunks_after
    ]

    assert actual_snapshot == original_snapshot

    await db_session.refresh(doc)

    assert doc.status == DocumentStatus.PENDING
    assert doc.processing_token == current_token


async def test_ingest_skips_chunk_persistence_when_document_deleted_mid_embedding(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    file_path = tmp_path / "mid-delete.txt"
    file_path.write_text("First chunk.\n\nSecond chunk.", encoding="utf-8")

    doc = await _create_document_record(
        db_session,
        workspace_id=workspace.id,
        file_path=file_path,
        filename="mid-delete.txt",
    )

    class DeleteMidEmbeddingProvider:
        def __init__(self) -> None:
            self._delegate = DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS)
            self._deleted = False

        async def embed_batch(
            self,
            texts: Sequence[str],
            *,
            task_type: EmbeddingTaskType = EmbeddingTaskType.RETRIEVAL_DOCUMENT,
        ) -> list[list[float]]:
            if not self._deleted:
                self._deleted = True
                async with worker_session() as delete_session, delete_session.begin():
                    await delete_session.execute(delete(Document).where(Document.id == doc.id))
            return await self._delegate.embed_batch(texts, task_type=task_type)

    embedder = BatchedEmbeddingService(
        DeleteMidEmbeddingProvider(),
        batch_size=2,
        dimensions=EMBEDDING_DIMENSIONS,
    )
    service = PgVectorAIService(
        session_factory=worker_session,
        embedder=embedder,
        chunker=RecursiveTextChunker(chunk_size=16, chunk_overlap=0),
    )

    result = await service.ingest_document(
        document_id=doc.id,
        workspace_id=workspace.id,
        file_path=file_path,
        filename="mid-delete.txt",
    )

    assert result.chunk_count == 0
    chunks = (
        await db_session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc.id))
    ).all()
    assert chunks == []


async def test_process_document_handles_document_deletion_mid_ingestion(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    storage = LocalStorage(tmp_path)
    storage_key = "documents/active-delete.txt"
    await storage.save(storage_key, b"Content deleted during active embedding.")

    doc = Document(
        workspace_id=workspace.id,
        filename="active-delete.txt",
        file_path=storage_key,
        status=DocumentStatus.PENDING,
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    class DeleteMidEmbeddingProvider:
        def __init__(self) -> None:
            self._delegate = DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS)
            self._deleted = False

        async def embed_batch(
            self,
            texts: Sequence[str],
            *,
            task_type: EmbeddingTaskType = EmbeddingTaskType.RETRIEVAL_DOCUMENT,
        ) -> list[list[float]]:
            if not self._deleted:
                self._deleted = True
                async with worker_session() as delete_session, delete_session.begin():
                    await delete_session.execute(delete(Document).where(Document.id == doc.id))
            return await self._delegate.embed_batch(texts, task_type=task_type)

    embedder = BatchedEmbeddingService(
        DeleteMidEmbeddingProvider(),
        batch_size=2,
        dimensions=EMBEDDING_DIMENSIONS,
    )
    service = PgVectorAIService(
        session_factory=worker_session,
        embedder=embedder,
        chunker=RecursiveTextChunker(chunk_size=16, chunk_overlap=0),
    )

    await process_document(doc.id, service, storage)

    assert (
        await db_session.scalar(
            select(Document.id)
            .where(Document.id == doc.id)
            .execution_options(populate_existing=True)
        )
    ) is None
    chunks = (
        await db_session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc.id))
    ).all()
    assert chunks == []

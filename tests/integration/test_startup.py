import asyncio
import logging
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import delete, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import settings
from app.main import app, lifespan
from app.models.document import Document, DocumentStatus
from app.models.user import User
from tests.integration.factories import create_user, create_workspace


async def test_startup_recovers_stale_pending_documents(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)

    now = datetime.now(UTC)
    stale_time = now - timedelta(seconds=settings.document_pending_timeout_seconds + 60)

    stale_document = Document(
        workspace_id=workspace.id,
        filename="stale.txt",
        file_path="documents/stale.txt",
        status=DocumentStatus.PENDING,
        created_at=stale_time,
        updated_at=stale_time,
    )

    fresh_document = Document(
        workspace_id=workspace.id,
        filename="fresh.txt",
        file_path="documents/fresh.txt",
        status=DocumentStatus.PENDING,
    )

    db_session.add_all([stale_document, fresh_document])
    await db_session.commit()

    factory = async_sessionmaker(
        db_session.bind,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )

    monkeypatch.setattr("app.main.SessionLocal", factory)

    async with lifespan(app):
        pass

    result = await db_session.scalars(select(Document).where(Document.workspace_id == workspace.id))
    documents = {document.filename: document for document in result.all()}
    await db_session.refresh(documents["stale.txt"])
    await db_session.refresh(documents["fresh.txt"])

    assert documents["stale.txt"].status == DocumentStatus.FAILED
    assert documents["stale.txt"].failure_reason is not None
    assert "timed out" in documents["stale.txt"].failure_reason.lower()

    assert documents["fresh.txt"].status == DocumentStatus.PENDING
    assert documents["fresh.txt"].failure_reason is None


async def test_periodic_recovery_marks_documents_stale_after_startup(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "document_recovery_interval_seconds", 0.05)

    factory = async_sessionmaker(
        engine,
        expire_on_commit=False,
        autoflush=False,
    )

    monkeypatch.setattr("app.main.SessionLocal", factory)

    user_id: uuid.UUID | None = None

    try:
        async with factory() as setup_session:
            user = await create_user(setup_session)
            user_id = user.id

            workspace = await create_workspace(
                setup_session,
                owner_id=user.id,
            )

            created_document = Document(
                workspace_id=workspace.id,
                filename="becomes-stale.txt",
                file_path="documents/becomes-stale.txt",
                status=DocumentStatus.PENDING,
            )

            setup_session.add(created_document)
            await setup_session.commit()

            document_id = created_document.id

        async with lifespan(app):
            async with factory() as session:
                pending_document = await session.get(
                    Document,
                    document_id,
                )

                assert pending_document is not None
                assert pending_document.status == DocumentStatus.PENDING

            stale_time = datetime.now(UTC) - timedelta(
                seconds=settings.document_pending_timeout_seconds + 60
            )

            async with factory() as session:
                await session.execute(
                    update(Document).where(Document.id == document_id).values(updated_at=stale_time)
                )
                await session.commit()

            async def wait_for_recovery() -> str | None:
                for _ in range(100):
                    async with factory() as session:
                        recovered_document = await session.get(
                            Document,
                            document_id,
                        )

                        if (
                            recovered_document is not None
                            and recovered_document.status == DocumentStatus.FAILED
                        ):
                            return recovered_document.failure_reason

                    await asyncio.sleep(0.02)

                pytest.fail("Periodic recovery did not mark the document as failed")

            failure_reason = await asyncio.wait_for(
                wait_for_recovery(),
                timeout=3.0,
            )

        assert failure_reason is not None
        assert "timed out" in failure_reason.lower()

        async with factory() as session:
            final_document = await session.get(
                Document,
                document_id,
            )

            assert final_document is not None
            assert final_document.status == DocumentStatus.FAILED
            assert final_document.failure_reason == failure_reason

    finally:
        if user_id is not None:
            async with factory() as cleanup_session:
                await cleanup_session.execute(delete(User).where(User.id == user_id))
                await cleanup_session.commit()


async def test_periodic_recovery_continues_after_database_error(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(settings, "document_recovery_interval_seconds", 0.05)

    factory = async_sessionmaker(
        db_session.bind,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    monkeypatch.setattr("app.main.SessionLocal", factory)

    recovery_mock = AsyncMock(
        side_effect=[
            SQLAlchemyError("Database unavailable"),
            0,
        ]
    )
    monkeypatch.setattr(
        "app.main.recover_stale_pending_documents",
        recovery_mock,
    )

    caplog.set_level(logging.INFO)

    async with lifespan(app):

        async def wait_for_recovery() -> None:
            for _ in range(100):
                if recovery_mock.await_count >= 2 and "Document recovery completed" in caplog.text:
                    return

                await asyncio.sleep(0.02)

            pytest.fail("Periodic recovery did not complete after database error")

        await asyncio.wait_for(wait_for_recovery(), timeout=3.0)

    assert recovery_mock.await_count >= 2
    assert "Document recovery failed" in caplog.text
    assert "Document recovery completed" in caplog.text


async def test_periodic_recovery_task_is_cancelled_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def fake_periodic_recovery() -> None:
        started.set()

        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(
        "app.main._recover_stale_documents",
        AsyncMock(),
    )
    monkeypatch.setattr(
        "app.main._periodic_document_recovery",
        fake_periodic_recovery,
    )

    dispose_mock = AsyncMock()
    monkeypatch.setattr(
        "app.main.engine",
        SimpleNamespace(dispose=dispose_mock),
    )

    async with lifespan(app):
        await asyncio.wait_for(started.wait(), timeout=3.0)
        assert not cancelled.is_set()

    assert cancelled.is_set()
    dispose_mock.assert_awaited_once()

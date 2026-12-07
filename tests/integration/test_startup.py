from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import settings
from app.main import app, lifespan
from app.models.document import Document, DocumentStatus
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

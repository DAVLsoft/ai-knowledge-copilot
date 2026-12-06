import logging
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.db.session import get_session
from app.models.document import Document
from app.models.workspace import Workspace
from app.services import workspace as workspace_service
from tests.fakes.storage import FakeStorage


def _make_session() -> MagicMock:
    session = MagicMock()
    session.scalar = AsyncMock()
    session.scalars = AsyncMock()
    session.delete = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.refresh = AsyncMock()
    return session


async def test_get_session_yields_session_from_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_session = MagicMock()
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=mock_session)
    cm.__aexit__ = AsyncMock(return_value=None)
    monkeypatch.setattr("app.db.session.SessionLocal", MagicMock(return_value=cm))

    yielded = [session async for session in get_session()]

    assert yielded == [mock_session]


async def test_update_workspace_rolls_back_on_unexpected_error() -> None:
    session = _make_session()
    owner_id = uuid.uuid4()
    ws = Workspace(id=uuid.uuid4(), name="Old", owner_id=owner_id)
    session.scalar.return_value = ws
    session.commit.side_effect = RuntimeError("connection dropped")

    with pytest.raises(RuntimeError, match="connection dropped"):
        await workspace_service.update_workspace(
            session, workspace_id=ws.id, owner_id=owner_id, name="New"
        )

    session.rollback.assert_awaited_once()


async def test_delete_workspace_handles_duplicate_and_missing_storage_keys() -> None:
    session = _make_session()
    storage = FakeStorage()
    owner_id = uuid.uuid4()
    ws = Workspace(id=uuid.uuid4(), name="Team", owner_id=owner_id)
    await storage.save("shared.txt", b"payload")

    docs_result = MagicMock()
    docs_result.all.return_value = [
        Document(workspace_id=ws.id, filename="a.txt", file_path="shared.txt"),
        Document(workspace_id=ws.id, filename="b.txt", file_path="shared.txt"),
        Document(workspace_id=ws.id, filename="gone.txt", file_path="missing.txt"),
    ]
    session.scalar.return_value = ws
    session.scalars.return_value = docs_result

    deleted = await workspace_service.delete_workspace(
        session, workspace_id=ws.id, owner_id=owner_id, storage=storage
    )

    assert deleted is True
    assert not await storage.exists("shared.txt")
    session.commit.assert_awaited_once()


async def test_delete_workspace_restores_files_and_logs_restore_errors_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = _make_session()
    storage = FakeStorage()
    owner_id = uuid.uuid4()
    ws = Workspace(id=uuid.uuid4(), name="Team", owner_id=owner_id)
    await storage.save("ok.txt", b"restore-me")
    await storage.save("broken.txt", b"cannot-restore")

    docs_result = MagicMock()
    docs_result.all.return_value = [
        Document(workspace_id=ws.id, filename="ok.txt", file_path="ok.txt"),
        Document(workspace_id=ws.id, filename="broken.txt", file_path="broken.txt"),
    ]
    session.scalar.return_value = ws
    session.scalars.return_value = docs_result
    session.commit.side_effect = RuntimeError("db commit failed")

    original_save = storage.save

    async def flaky_save(key: str, data: bytes) -> None:
        if key == "broken.txt":
            raise OSError("disk full")
        await original_save(key, data)

    monkeypatch.setattr(storage, "save", flaky_save)

    with (
        caplog.at_level(logging.ERROR, logger="app.services.workspace"),
        pytest.raises(RuntimeError, match="db commit failed"),
    ):
        await workspace_service.delete_workspace(
            session, workspace_id=ws.id, owner_id=owner_id, storage=storage
        )

    session.rollback.assert_awaited_once()
    assert await storage.read("ok.txt") == b"restore-me"
    assert any("Failed to restore file broken.txt" in rec.message for rec in caplog.records)

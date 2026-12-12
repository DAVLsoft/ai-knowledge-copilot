import asyncio
import logging
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Literal, cast
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ConflictError, WorkspaceQuotaExceededError
from app.db.session import get_session
from app.models.workspace import Workspace
from app.services import workspace as workspace_service
from tests.fakes.storage import FakeStorage


def make_session() -> MagicMock:
    session = MagicMock()
    session.execute = AsyncMock()
    session.scalar = AsyncMock()
    session.scalars = AsyncMock()
    session.add = MagicMock()
    session.delete = AsyncMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    session.rollback = AsyncMock()
    return session


def make_storage() -> MagicMock:
    storage = MagicMock()
    storage.exists = AsyncMock(return_value=True)
    storage.read = AsyncMock(return_value=b"document content")
    storage.delete = AsyncMock()
    storage.save = AsyncMock()
    return storage


def make_integrity_error() -> IntegrityError:
    return IntegrityError("statement", {}, Exception("duplicate"))


# ---------------------------------------------------------------------------
# list_workspaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sort_by", "sort_order"),
    [
        ("name", "asc"),
        ("name", "desc"),
        ("created_at", "asc"),
        ("created_at", "desc"),
        ("updated_at", "asc"),
        ("updated_at", "desc"),
    ],
)
async def test_list_workspaces_with_sorting(
    sort_by: Literal["name", "created_at", "updated_at"],
    sort_order: Literal["asc", "desc"],
) -> None:
    session = make_session()
    owner_id = uuid4()
    now = datetime.now(UTC)
    workspace = Workspace(
        id=uuid4(), name="Engineering", owner_id=owner_id, created_at=now, updated_at=now
    )

    session.scalar.return_value = 1
    result = MagicMock()
    result.all.return_value = [(workspace, 2)]
    session.execute.return_value = result

    page = await workspace_service.list_workspaces(
        cast(AsyncSession, session),
        owner_id=owner_id,
        sort_by=sort_by,
        sort_order=sort_order,
    )

    assert [(item.id, item.documents_count) for item in page.items] == [(workspace.id, 2)]
    assert page.total == 1
    session.scalar.assert_awaited_once()
    session.execute.assert_awaited_once()


@pytest.mark.parametrize(
    ("search", "expected_count"),
    [
        (None, 2),
        ("", 2),
        ("   ", 2),
        ("Engineering", 1),
    ],
)
async def test_list_workspaces_search(
    search: str | None,
    expected_count: int,
) -> None:
    session = make_session()
    owner_id = uuid4()

    session.scalar.return_value = expected_count
    result = MagicMock()
    result.all.return_value = []
    session.execute.return_value = result

    page = await workspace_service.list_workspaces(
        cast(AsyncSession, session),
        owner_id=owner_id,
        search=search,
    )

    assert page.items == []
    assert page.total == expected_count
    session.scalar.assert_awaited_once()

    if expected_count:
        session.execute.assert_awaited_once()
    else:
        session.execute.assert_not_awaited()


@pytest.mark.parametrize(
    ("offset", "total"),
    [
        (0, 0),
        (1, 1),
        (10, 5),
    ],
)
async def test_list_workspaces_returns_empty_page(
    offset: int,
    total: int,
) -> None:
    session = make_session()
    session.scalar.return_value = total

    page = await workspace_service.list_workspaces(
        cast(AsyncSession, session),
        owner_id=uuid4(),
        offset=offset,
    )

    assert page.items == []
    assert page.total == total
    assert page.offset == offset
    session.execute.assert_not_awaited()


# ---------------------------------------------------------------------------
# create_workspace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("current_count", [0, 1, 2])
async def test_create_workspace_within_quota(
    monkeypatch: pytest.MonkeyPatch,
    current_count: int,
) -> None:
    monkeypatch.setattr(settings, "workspace_max_per_user", 3)

    session = make_session()
    owner_id = uuid4()
    session.scalar.return_value = current_count

    workspace = await workspace_service.create_workspace(
        cast(AsyncSession, session),
        name="Engineering",
        owner_id=owner_id,
    )

    assert isinstance(workspace, Workspace)
    assert workspace.name == "Engineering"
    assert workspace.owner_id == owner_id

    session.execute.assert_awaited_once()
    session.scalar.assert_awaited_once()
    session.add.assert_called_once_with(workspace)
    session.commit.assert_awaited_once()
    session.refresh.assert_awaited_once_with(workspace)
    session.rollback.assert_not_awaited()


async def test_create_workspace_rejects_when_quota_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "workspace_max_per_user", 3)

    session = make_session()
    session.scalar.return_value = 3

    with pytest.raises(
        WorkspaceQuotaExceededError,
        match="Workspace limit reached",
    ):
        await workspace_service.create_workspace(
            cast(AsyncSession, session),
            name="Fourth workspace",
            owner_id=uuid4(),
        )

    session.add.assert_not_called()
    session.commit.assert_not_awaited()
    session.refresh.assert_not_awaited()
    session.rollback.assert_awaited_once()


async def test_create_workspace_handles_integrity_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "workspace_max_per_user", 3)

    session = make_session()
    session.scalar.return_value = 1
    session.commit.side_effect = make_integrity_error()

    with pytest.raises(ConflictError, match="already exists"):
        await workspace_service.create_workspace(
            cast(AsyncSession, session),
            name="Duplicate",
            owner_id=uuid4(),
        )

    session.rollback.assert_awaited_once()
    session.refresh.assert_not_awaited()


@pytest.mark.parametrize("failure_point", ["execute", "commit"])
async def test_create_workspace_rolls_back_on_unexpected_error(
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    monkeypatch.setattr(settings, "workspace_max_per_user", 3)

    session = make_session()
    session.scalar.return_value = 1

    failing_method = getattr(session, failure_point)
    failing_method.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await workspace_service.create_workspace(
            cast(AsyncSession, session),
            name="Engineering",
            owner_id=uuid4(),
        )

    session.rollback.assert_awaited_once()


# ---------------------------------------------------------------------------
# get_owned_workspace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("found", [True, False])
async def test_get_owned_workspace(found: bool) -> None:
    session = make_session()
    workspace = Workspace(name="Engineering", owner_id=uuid4()) if found else None
    session.scalar.return_value = workspace

    result = await workspace_service.get_owned_workspace(
        cast(AsyncSession, session),
        workspace_id=uuid4(),
        owner_id=uuid4(),
    )

    assert result is workspace
    session.scalar.assert_awaited_once()


# ---------------------------------------------------------------------------
# update_workspace
# ---------------------------------------------------------------------------


async def test_update_workspace_success() -> None:
    session = make_session()
    workspace = Workspace(name="Old name", owner_id=uuid4())
    session.scalar.return_value = workspace

    result = await workspace_service.update_workspace(
        cast(AsyncSession, session),
        workspace_id=uuid4(),
        owner_id=workspace.owner_id,
        name="New name",
    )

    assert result is workspace
    assert workspace.name == "New name"
    session.commit.assert_awaited_once()
    session.refresh.assert_awaited_once_with(workspace)
    session.rollback.assert_not_awaited()


async def test_update_workspace_not_found() -> None:
    session = make_session()
    session.scalar.return_value = None

    result = await workspace_service.update_workspace(
        cast(AsyncSession, session),
        workspace_id=uuid4(),
        owner_id=uuid4(),
        name="New name",
    )

    assert result is None
    session.commit.assert_not_awaited()
    session.refresh.assert_not_awaited()
    session.rollback.assert_not_awaited()


async def test_update_workspace_handles_integrity_error() -> None:
    session = make_session()
    workspace = Workspace(name="Old name", owner_id=uuid4())
    session.scalar.return_value = workspace
    session.commit.side_effect = make_integrity_error()

    with pytest.raises(ConflictError, match="already exists"):
        await workspace_service.update_workspace(
            cast(AsyncSession, session),
            workspace_id=uuid4(),
            owner_id=workspace.owner_id,
            name="Duplicate",
        )

    session.rollback.assert_awaited_once()


async def test_update_workspace_rolls_back_on_unexpected_error() -> None:
    session = make_session()
    workspace = Workspace(name="Old name", owner_id=uuid4())
    session.scalar.return_value = workspace
    session.commit.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await workspace_service.update_workspace(
            cast(AsyncSession, session),
            workspace_id=uuid4(),
            owner_id=workspace.owner_id,
            name="New name",
        )

    session.rollback.assert_awaited_once()


# ---------------------------------------------------------------------------
# get_session
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# delete_workspace
# ---------------------------------------------------------------------------


async def test_delete_workspace_not_found() -> None:
    session = make_session()
    session.scalar.return_value = None
    storage = make_storage()

    result = await workspace_service.delete_workspace(
        cast(AsyncSession, session),
        workspace_id=uuid4(),
        owner_id=uuid4(),
        storage=storage,
    )

    assert result is False
    session.scalars.assert_not_awaited()
    session.delete.assert_not_awaited()
    session.commit.assert_not_awaited()


async def test_delete_workspace_without_documents() -> None:
    session = make_session()
    workspace = Workspace(name="Engineering", owner_id=uuid4())
    session.scalar.return_value = workspace

    documents_result = MagicMock()
    documents_result.all.return_value = []
    session.scalars.return_value = documents_result

    storage = make_storage()

    result = await workspace_service.delete_workspace(
        cast(AsyncSession, session),
        workspace_id=uuid4(),
        owner_id=workspace.owner_id,
        storage=storage,
    )

    assert result is True
    session.delete.assert_awaited_once_with(workspace)
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()
    storage.exists.assert_not_awaited()
    storage.delete.assert_not_awaited()


async def test_delete_workspace_removes_existing_files() -> None:
    session = make_session()
    workspace = Workspace(name="Engineering", owner_id=uuid4())
    session.scalar.return_value = workspace

    documents = [
        SimpleNamespace(file_path="documents/report.txt"),
        SimpleNamespace(file_path="documents/notes.txt"),
    ]
    documents_result = MagicMock()
    documents_result.all.return_value = documents
    session.scalars.return_value = documents_result

    storage = make_storage()

    result = await workspace_service.delete_workspace(
        cast(AsyncSession, session),
        workspace_id=uuid4(),
        owner_id=workspace.owner_id,
        storage=storage,
    )

    assert result is True
    assert storage.exists.await_count == 2
    assert storage.read.await_count == 2
    assert storage.delete.await_count == 2
    session.delete.assert_awaited_once_with(workspace)
    session.commit.assert_awaited_once()


async def test_delete_workspace_skips_missing_files() -> None:
    session = make_session()
    workspace = Workspace(name="Engineering", owner_id=uuid4())
    session.scalar.return_value = workspace

    documents_result = MagicMock()
    documents_result.all.return_value = [
        SimpleNamespace(file_path="documents/missing.txt"),
    ]
    session.scalars.return_value = documents_result

    storage = make_storage()
    storage.exists.return_value = False

    result = await workspace_service.delete_workspace(
        cast(AsyncSession, session),
        workspace_id=uuid4(),
        owner_id=workspace.owner_id,
        storage=storage,
    )

    assert result is True
    storage.exists.assert_awaited_once()
    storage.read.assert_not_awaited()
    storage.delete.assert_not_awaited()
    session.commit.assert_awaited_once()


async def test_delete_workspace_deduplicates_storage_keys() -> None:
    session = make_session()
    workspace = Workspace(name="Engineering", owner_id=uuid4())
    session.scalar.return_value = workspace

    documents_result = MagicMock()
    documents_result.all.return_value = [
        SimpleNamespace(file_path="documents/shared.txt"),
        SimpleNamespace(file_path="documents/shared.txt"),
    ]
    session.scalars.return_value = documents_result

    storage = make_storage()

    result = await workspace_service.delete_workspace(
        cast(AsyncSession, session),
        workspace_id=uuid4(),
        owner_id=workspace.owner_id,
        storage=storage,
    )

    assert result is True
    storage.exists.assert_awaited_once_with("documents/shared.txt")
    storage.read.assert_awaited_once_with("documents/shared.txt")
    storage.delete.assert_awaited_once_with("documents/shared.txt")


@pytest.mark.parametrize("failure_point", ["read", "delete", "commit"])
async def test_delete_workspace_rolls_back_and_restores_files(
    failure_point: str,
) -> None:
    session = make_session()
    workspace = Workspace(name="Engineering", owner_id=uuid4())
    session.scalar.return_value = workspace

    documents_result = MagicMock()
    documents_result.all.return_value = [
        SimpleNamespace(file_path="documents/report.txt"),
    ]
    session.scalars.return_value = documents_result

    storage = make_storage()

    if failure_point == "read":
        storage.read.side_effect = RuntimeError("Storage read failed")
    elif failure_point == "delete":
        storage.delete.side_effect = RuntimeError("Storage delete failed")
    else:
        session.commit.side_effect = RuntimeError("Database commit failed")

    with pytest.raises(RuntimeError):
        await workspace_service.delete_workspace(
            cast(AsyncSession, session),
            workspace_id=uuid4(),
            owner_id=workspace.owner_id,
            storage=storage,
        )

    session.rollback.assert_awaited_once()

    if failure_point == "read":
        storage.delete.assert_not_awaited()
        storage.save.assert_not_awaited()
    else:
        storage.save.assert_awaited_once_with(
            "documents/report.txt",
            b"document content",
        )


async def test_delete_workspace_writes_each_backup_before_reading_the_next_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = make_session()
    workspace = Workspace(name="Engineering", owner_id=uuid4())
    session.scalar.return_value = workspace
    keys = ("documents/first.txt", "documents/second.txt")
    documents_result = MagicMock()
    documents_result.all.return_value = [SimpleNamespace(file_path=key) for key in keys]
    session.scalars.return_value = documents_result
    storage = FakeStorage()
    await storage.save(keys[0], b"First backup")
    await storage.save(keys[1], b"Second backup")
    read = storage.read

    async def check_previous_backup(key: str) -> bytes:
        if key == keys[1]:
            backup_dir = await asyncio.to_thread(lambda: next(tmp_path.iterdir()))
            assert await asyncio.to_thread((backup_dir / "0").read_bytes) == b"First backup"
        return await read(key)

    monkeypatch.setattr(storage, "read", check_previous_backup)
    monkeypatch.setattr(
        workspace_service, "TemporaryDirectory", partial(TemporaryDirectory, dir=tmp_path)
    )
    assert await workspace_service.delete_workspace(
        cast(AsyncSession, session),
        workspace_id=uuid4(),
        owner_id=workspace.owner_id,
        storage=storage,
    )
    assert not storage.files
    assert not await asyncio.to_thread(lambda: list(tmp_path.iterdir()))


async def test_delete_workspace_logs_file_restore_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = make_session()
    workspace = Workspace(name="Engineering", owner_id=uuid4())
    session.scalar.return_value = workspace

    documents_result = MagicMock()
    documents_result.all.return_value = [
        SimpleNamespace(file_path="documents/report.txt"),
    ]
    session.scalars.return_value = documents_result

    storage = make_storage()
    session.commit.side_effect = RuntimeError("Database commit failed")
    storage.save.side_effect = OSError("Cannot restore file")

    with pytest.raises(RuntimeError, match="Database commit failed"):
        await workspace_service.delete_workspace(
            cast(AsyncSession, session),
            workspace_id=uuid4(),
            owner_id=workspace.owner_id,
            storage=storage,
        )

    session.rollback.assert_awaited_once()
    storage.save.assert_awaited_once()
    assert "Failed to restore file" in caplog.text


async def test_delete_workspace_restores_files_and_logs_restore_errors_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = make_session()
    workspace = Workspace(name="Engineering", owner_id=uuid4())
    session.scalar.return_value = workspace

    documents_result = MagicMock()
    documents_result.all.return_value = [
        SimpleNamespace(file_path="documents/ok.txt"),
        SimpleNamespace(file_path="documents/broken.txt"),
    ]
    session.scalars.return_value = documents_result

    storage = make_storage()
    session.commit.side_effect = RuntimeError("Database commit failed")

    original_save = storage.save

    async def flaky_save(key: str, data: bytes) -> None:
        if key == "documents/broken.txt":
            raise OSError("Disk full")
        await original_save(key, data)

    monkeypatch.setattr(storage, "save", flaky_save)

    with (
        caplog.at_level(logging.ERROR, logger="app.services.workspace"),
        pytest.raises(RuntimeError, match="Database commit failed"),
    ):
        await workspace_service.delete_workspace(
            cast(AsyncSession, session),
            workspace_id=uuid4(),
            owner_id=workspace.owner_id,
            storage=storage,
        )

    session.rollback.assert_awaited_once()
    assert original_save.await_count == 1
    assert "Failed to restore file documents/broken.txt" in caplog.text

from typing import cast
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import WorkspaceQuotaExceededError
from app.models.workspace import Workspace
from app.services import workspace as workspace_service


async def test_create_workspace_within_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner_id = uuid4()
    session = MagicMock()

    session.execute = AsyncMock()
    session.scalar = AsyncMock(return_value=9)
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    session.rollback = AsyncMock()

    monkeypatch.setattr(settings, "workspace_max_per_user", 10)

    workspace = await workspace_service.create_workspace(
        session=cast(AsyncSession, session),
        name="Engineering",
        owner_id=owner_id,
    )

    assert isinstance(workspace, Workspace)
    assert workspace.name == "Engineering"
    assert workspace.owner_id == owner_id

    session.execute.assert_awaited_once()
    session.scalar.assert_awaited_once()
    statement = session.scalar.await_args.args[0]
    compiled_sql = str(statement)

    assert "workspaces.owner_id" in compiled_sql
    session.add.assert_called_once_with(workspace)
    session.commit.assert_awaited_once()
    session.refresh.assert_awaited_once_with(workspace)
    session.rollback.assert_not_awaited()


async def test_create_workspace_rejects_when_quota_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner_id = uuid4()
    session = MagicMock()

    session.execute = AsyncMock()
    session.scalar = AsyncMock(return_value=10)
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    session.rollback = AsyncMock()

    monkeypatch.setattr(settings, "workspace_max_per_user", 10)

    with pytest.raises(
        WorkspaceQuotaExceededError,
        match="Workspace limit reached",
    ):
        await workspace_service.create_workspace(
            session=cast(AsyncSession, session),
            name="Eleventh workspace",
            owner_id=owner_id,
        )

    session.execute.assert_awaited_once()
    session.scalar.assert_awaited_once()
    session.add.assert_not_called()
    session.commit.assert_not_awaited()
    session.refresh.assert_not_awaited()
    session.rollback.assert_awaited_once()

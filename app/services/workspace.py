import asyncio
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ConflictError, WorkspaceQuotaExceededError
from app.models.document import Document
from app.models.user import User
from app.models.workspace import Workspace
from app.schemas.pagination import WorkspaceListResponse
from app.schemas.workspace import WorkspaceListItem, WorkspaceRead
from app.services.storage import StorageBackend

logger = logging.getLogger(__name__)


async def list_workspaces(
    session: AsyncSession,
    *,
    owner_id: UUID,
    offset: int = 0,
    limit: int = 50,
    search: str | None = None,
    sort_by: Literal["name", "created_at", "updated_at"] = "created_at",
    sort_order: Literal["asc", "desc"] = "asc",
) -> WorkspaceListResponse:
    query = select(Workspace).where(Workspace.owner_id == owner_id)

    term = (search or "").strip()
    if term:
        query = query.where(Workspace.name.icontains(term, autoescape=True))

    total = await session.scalar(select(func.count()).select_from(query.subquery())) or 0

    if offset >= total:
        return WorkspaceListResponse(items=[], total=total, limit=limit, offset=offset)

    sort_columns = {
        "name": Workspace.name,
        "created_at": Workspace.created_at,
        "updated_at": Workspace.updated_at,
    }

    sort_column = sort_columns[sort_by]
    ordering = sort_column.desc() if sort_order == "desc" else sort_column.asc()

    documents_count = (
        select(func.count(Document.id))
        .where(Document.workspace_id == Workspace.id)
        .correlate(Workspace)
        .scalar_subquery()
        .label("documents_count")
    )

    result = await session.execute(
        query.add_columns(documents_count)
        .order_by(ordering, Workspace.id)
        .offset(offset)
        .limit(limit)
    )

    items = [
        WorkspaceListItem(
            **WorkspaceRead.model_validate(workspace).model_dump(), documents_count=count
        )
        for workspace, count in result.all()
    ]

    return WorkspaceListResponse(items=items, total=total, limit=limit, offset=offset)


async def create_workspace(
    session: AsyncSession,
    *,
    name: str,
    owner_id: UUID,
) -> Workspace:
    try:
        await session.execute(select(User.id).where(User.id == owner_id).with_for_update())

        workspace_count = (
            await session.scalar(
                select(func.count()).select_from(Workspace).where(Workspace.owner_id == owner_id)
            )
            or 0
        )

        if workspace_count >= settings.workspace_max_per_user:
            raise WorkspaceQuotaExceededError("Workspace limit reached")

        workspace = Workspace(name=name, owner_id=owner_id)

        session.add(workspace)
        await session.commit()

    except IntegrityError as exc:
        await session.rollback()
        raise ConflictError("A workspace with this name already exists") from exc

    except Exception:
        await session.rollback()
        raise

    await session.refresh(workspace)

    return workspace


async def get_owned_workspace(
    session: AsyncSession,
    *,
    workspace_id: UUID,
    owner_id: UUID,
) -> Workspace | None:
    return await session.scalar(
        select(Workspace).where(
            Workspace.id == workspace_id,
            Workspace.owner_id == owner_id,
        )
    )


async def update_workspace(
    session: AsyncSession,
    *,
    workspace_id: UUID,
    owner_id: UUID,
    name: str,
) -> Workspace | None:
    try:
        workspace = await session.scalar(
            select(Workspace)
            .where(
                Workspace.id == workspace_id,
                Workspace.owner_id == owner_id,
            )
            .with_for_update()
        )

        if workspace is None:
            return None

        workspace.name = name

        await session.commit()
        await session.refresh(workspace)

        return workspace

    except IntegrityError as exc:
        await session.rollback()
        raise ConflictError("A workspace with this name already exists") from exc

    except Exception:
        await session.rollback()
        raise


async def delete_workspace(
    session: AsyncSession,
    *,
    workspace_id: UUID,
    owner_id: UUID,
    storage: StorageBackend,
) -> bool:
    workspace = await session.scalar(
        select(Workspace)
        .where(
            Workspace.id == workspace_id,
            Workspace.owner_id == owner_id,
        )
        .with_for_update()
    )

    if workspace is None:
        return False

    with TemporaryDirectory(prefix="copilot-workspace-delete-") as backup_dir:
        deleted_keys: list[str] = []
        backups: dict[str, Path] = {}

        try:
            documents_result = await session.scalars(
                select(Document).where(Document.workspace_id == workspace.id)
            )
            for document in documents_result.all():
                storage_key = document.file_path
                if storage_key in backups or not await storage.exists(storage_key):
                    continue
                backup = Path(backup_dir) / str(len(backups))
                await asyncio.to_thread(backup.write_bytes, await storage.read(storage_key))
                backups[storage_key] = backup

            for storage_key in backups:
                deleted_keys.append(storage_key)
                await storage.delete(storage_key)

            await session.delete(workspace)
            await session.commit()
        except Exception:
            await session.rollback()
            for storage_key in deleted_keys:
                try:
                    await storage.save(
                        storage_key, await asyncio.to_thread(backups[storage_key].read_bytes)
                    )
                except Exception:
                    logger.exception(
                        "Failed to restore file %s after workspace deletion error",
                        storage_key,
                    )
            raise

    return True

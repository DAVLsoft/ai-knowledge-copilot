import logging
from collections.abc import Sequence
from typing import Literal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError
from app.models.document import Document
from app.models.workspace import Workspace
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
) -> Sequence[Workspace]:
    query = select(Workspace).where(Workspace.owner_id == owner_id)

    if search and search.strip():
        query = query.where(Workspace.name.ilike(f"%{search.strip()}%"))

    sort_columns = {
        "name": Workspace.name,
        "created_at": Workspace.created_at,
        "updated_at": Workspace.updated_at,
    }

    sort_column = sort_columns[sort_by]

    if sort_order == "desc":
        query = query.order_by(sort_column.desc(), Workspace.id)
    else:
        query = query.order_by(sort_column.asc(), Workspace.id)

    result = await session.scalars(query.offset(offset).limit(limit))

    return result.all()


async def create_workspace(
    session: AsyncSession,
    *,
    name: str,
    owner_id: UUID,
) -> Workspace:
    workspace = Workspace(name=name, owner_id=owner_id)

    try:
        session.add(workspace)
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        raise ConflictError("A workspace with this name already exists") from exc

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

    deleted_keys: list[str] = []
    backups: dict[str, bytes] = {}

    try:
        documents_result = await session.scalars(
            select(Document).where(Document.workspace_id == workspace.id)
        )
        documents = documents_result.all()

        for document in documents:
            storage_key = document.file_path

            if storage_key in backups:
                continue

            if await storage.exists(storage_key):
                backups[storage_key] = await storage.read(storage_key)

        for storage_key in backups:
            deleted_keys.append(storage_key)
            await storage.delete(storage_key)

        await session.delete(workspace)
        await session.commit()

        return True

    except Exception:
        await session.rollback()

        for storage_key in deleted_keys:
            try:
                await storage.save(storage_key, backups[storage_key])
            except Exception:
                logger.exception(
                    "Failed to restore file %s after workspace deletion error",
                    storage_key,
                )

        raise

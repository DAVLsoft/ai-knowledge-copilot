from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError
from app.models.workspace import Workspace


async def list_workspaces(
    session: AsyncSession,
    *,
    owner_id: UUID,
    search: str | None = None,
    offset: int = 0,
    limit: int = 50,
    sort_by: str = "created_at",
    sort_order: str = "asc",
) -> tuple[Sequence[Workspace], int]:
    query = select(Workspace).where(Workspace.owner_id == owner_id)

    term = (search or "").strip()
    if term:
        query = query.where(Workspace.name.icontains(term, autoescape=True))

    total = await session.scalar(select(func.count()).select_from(query.subquery())) or 0
    if offset >= total:
        return [], total

    columns = {
        "name": Workspace.name,
        "created_at": Workspace.created_at,
        "updated_at": Workspace.updated_at,
    }

    column = columns[sort_by]
    ordering = column.desc() if sort_order == "desc" else column.asc()

    result = await session.scalars(
        query.order_by(ordering, Workspace.id).offset(offset).limit(limit)
    )

    return result.all(), total


async def create_workspace(session: AsyncSession, *, name: str, owner_id: UUID) -> Workspace:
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
    session: AsyncSession, *, workspace_id: UUID, owner_id: UUID
) -> Workspace | None:
    return await session.scalar(
        select(Workspace).where(
            Workspace.id == workspace_id,
            Workspace.owner_id == owner_id,
        )
    )

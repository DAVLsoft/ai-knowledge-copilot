from pydantic import BaseModel, Field

from app.schemas.document import DocumentRead
from app.schemas.workspace import WorkspaceListItem


class PaginationMetadata(BaseModel):
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class WorkspaceListResponse(PaginationMetadata):
    items: list[WorkspaceListItem]


class DocumentListResponse(PaginationMetadata):
    items: list[DocumentRead]

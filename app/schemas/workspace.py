from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.models.chat_message import ChatMessageRole
from app.services.ai import SourceCitation


class WorkspaceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]


class WorkspaceUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=255,
        ),
    ]

    @model_validator(mode="after")
    def validate_name_provided(self) -> "WorkspaceUpdate":
        if "name" not in self.model_fields_set or self.name is None:
            raise ValueError("At least one field must be provided")
        return self


class WorkspaceRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    owner_id: UUID
    created_at: datetime
    updated_at: datetime


class WorkspaceListItem(WorkspaceRead):
    documents_count: int


class ChatRequest(BaseModel):
    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=4000,
        ),
    ]
    chat_id: UUID


class WorkspaceChatMessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: ChatMessageRole
    content: str
    sources: list[SourceCitation]
    created_at: datetime


class WorkspaceListParams(BaseModel):
    limit: int = Field(default=50, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    search: str | None = Field(default=None, max_length=255)
    sort_by: Literal["name", "created_at", "updated_at"] = "created_at"
    sort_order: Literal["asc", "desc"] = "asc"

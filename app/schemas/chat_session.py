from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StringConstraints

ChatTitle = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ChatSessionCreate(BaseModel):
    title: ChatTitle | None = None


class ChatSessionUpdate(BaseModel):
    title: ChatTitle


class ChatMessageCreate(BaseModel):
    question: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=4000),
    ]


class ChatSessionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    workspace_id: UUID
    user_id: UUID
    title: str
    created_at: datetime
    updated_at: datetime

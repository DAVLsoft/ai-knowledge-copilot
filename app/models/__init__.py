# Import every model here so Base.metadata is complete for Alembic.
from app.db.base import Base
from app.models.auth_rate_limit import AuthRateLimit
from app.models.chat_message import WorkspaceChatMessage
from app.models.chat_query_event import ChatQueryEvent
from app.models.chat_session import ChatSession
from app.models.document import Document
from app.models.document_chunk import EMBEDDING_DIMENSIONS, DocumentChunk
from app.models.refresh_session import RefreshSession
from app.models.user import User
from app.models.workspace import Workspace

__all__ = [
    "EMBEDDING_DIMENSIONS",
    "AuthRateLimit",
    "Base",
    "ChatQueryEvent",
    "ChatSession",
    "Document",
    "DocumentChunk",
    "RefreshSession",
    "User",
    "Workspace",
    "WorkspaceChatMessage",
]

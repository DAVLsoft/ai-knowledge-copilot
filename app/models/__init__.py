# Import every model here so Base.metadata is complete for Alembic.
from app.db.base import Base
from app.models.auth_rate_limit import AuthRateLimit
from app.models.chat_message import WorkspaceChatMessage
from app.models.document import Document
from app.models.refresh_session import RefreshSession
from app.models.document_chunk import EMBEDDING_DIMENSIONS, DocumentChunk
from app.models.user import User
from app.models.workspace import Workspace

__all__ = [
    "AuthRateLimit",
    "EMBEDDING_DIMENSIONS",
    "Base",
    "Document",
    "RefreshSession",
    "DocumentChunk",
    "User",
    "Workspace",
    "WorkspaceChatMessage",
]

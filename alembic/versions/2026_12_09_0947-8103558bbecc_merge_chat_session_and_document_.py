"""merge chat session and document processing migrations

Revision ID: 8103558bbecc
Revises: 7a1a8e65ed49, ceb515965370
Create Date: 2026-12-09 09:47:57.988013+00:00

"""

from collections.abc import Sequence

# revision identifiers, used by Alembic.
revision: str = "8103558bbecc"
down_revision: str | Sequence[str] | None = ("7a1a8e65ed49", "ceb515965370")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass

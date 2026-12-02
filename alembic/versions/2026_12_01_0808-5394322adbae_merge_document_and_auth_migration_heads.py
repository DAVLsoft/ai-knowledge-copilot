"""merge document and auth migration heads

Revision ID: 5394322adbae
Revises: 4a7ac8ac4d01, 170b7ad273d5
Create Date: 2026-12-01 08:08:26.946729+00:00

"""

from collections.abc import Sequence

# revision identifiers, used by Alembic.
revision: str = "5394322adbae"
down_revision: str | Sequence[str] | None = ("4a7ac8ac4d01", "170b7ad273d5")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass

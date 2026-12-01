"""Remove user-managed topics, tags, and database rules.

Revision ID: 20261202_0033
Revises: 20261201_0032
"""

from collections.abc import Sequence

from alembic import op

revision = "20261202_0033"
down_revision: str | Sequence[str] | None = "20261201_0032"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Discard metadata now represented by Drive folders and RULES.md files."""
    for table_name in ("note_topics", "note_tags", "topics", "tags", "rules"):
        op.drop_table(table_name, if_exists=True)


def downgrade() -> None:
    """The removed metadata is intentionally not recreated on downgrade."""

"""Track whether a note was created by this application.

Revision ID: 20261120_0015
Revises: 20261119_0014
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision = "20261120_0015"
down_revision: str | Sequence[str] | None = "20261119_0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Historical notes have no origin record. Preserve their existing direct-retrieval
    # behavior; notes found by future Drive syncs are explicitly marked external.
    op.add_column(
        "notes",
        sa.Column("is_app_created", sa.Boolean(), nullable=False, server_default=sa.true()),
    )
    op.alter_column("notes", "is_app_created", server_default=None)


def downgrade() -> None:
    op.drop_column("notes", "is_app_created")

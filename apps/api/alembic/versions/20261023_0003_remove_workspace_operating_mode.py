"""Remove automatic assistant operating mode.

Revision ID: 20261023_0003
Revises: 20261022_0002
Create Date: 2026-10-23
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20261023_0003"
down_revision: str | None = "20261022_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("workspaces") as batch_op:
        batch_op.drop_column("operating_mode")


def downgrade() -> None:
    with op.batch_alter_table("workspaces") as batch_op:
        batch_op.add_column(
            sa.Column(
                "operating_mode",
                sa.String(length=20),
                nullable=False,
                server_default="manual",
            )
        )

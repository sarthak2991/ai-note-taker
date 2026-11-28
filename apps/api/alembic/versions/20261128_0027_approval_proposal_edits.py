"""Persist validated edits to pending approval proposals.

Revision ID: 20261128_0027
Revises: 20261128_0026
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261128_0027"
down_revision: str | Sequence[str] | None = "20261128_0026"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("approval_requests") as batch:
        batch.add_column(sa.Column("edited_proposal", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("edited_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("edited_by_user_id", sa.String(length=36), nullable=True))
        batch.create_foreign_key(
            "fk_approval_requests_edited_by_user",
            "users",
            ["edited_by_user_id"],
            ["id"],
            ondelete="RESTRICT",
        )


def downgrade() -> None:
    with op.batch_alter_table("approval_requests") as batch:
        batch.drop_constraint("fk_approval_requests_edited_by_user", type_="foreignkey")
        batch.drop_column("edited_by_user_id")
        batch.drop_column("edited_at")
        batch.drop_column("edited_proposal")

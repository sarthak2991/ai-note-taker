"""Add non-secret user AI preferences."""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261129_0028"
down_revision: str | Sequence[str] | None = "20261128_0027"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("users") as batch:
        batch.add_column(
            sa.Column(
                "ai_preferences",
                sa.JSON(),
                nullable=False,
                server_default=sa.text("'{}'"),
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("users") as batch:
        batch.drop_column("ai_preferences")

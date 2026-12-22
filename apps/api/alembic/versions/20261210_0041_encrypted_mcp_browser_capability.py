"""Persist encrypted MCP browser review capabilities for idempotent replay."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision = "20261210_0041"
down_revision: str | Sequence[str] | None = "20261210_0040"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("mcp_add_sessions") as batch:
        batch.add_column(sa.Column("encrypted_browser_state", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("mcp_add_sessions") as batch:
        batch.drop_column("encrypted_browser_state")

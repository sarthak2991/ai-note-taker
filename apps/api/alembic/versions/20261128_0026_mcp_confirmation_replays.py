"""Persist completed MCP confirmation replay results.

Revision ID: 20261128_0026
Revises: 20261128_0025
"""
from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261128_0026"
down_revision: str | Sequence[str] | None = "20261128_0025"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

def upgrade() -> None:
    with op.batch_alter_table("mcp_add_sessions") as batch:
        batch.add_column(sa.Column("confirmation_request_hash", sa.String(length=64)))
        batch.add_column(sa.Column("confirmation_result", sa.JSON()))

def downgrade() -> None:
    with op.batch_alter_table("mcp_add_sessions") as batch:
        batch.drop_column("confirmation_result")
        batch.drop_column("confirmation_request_hash")

"""Persist idempotent assistant-request responses.

Revision ID: 20261201_0032
Revises: 20261130_0031
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261201_0032"
down_revision: str | Sequence[str] | None = "20261130_0031"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "assistant_request_replays",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("workspace_id", sa.String(length=36), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("requested_by_user_id", sa.String(length=36), sa.ForeignKey("users.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("idempotency_key_hash", sa.String(length=64), nullable=False),
        sa.Column("request_hash", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("response_payload", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("workspace_id", "requested_by_user_id", "idempotency_key_hash", name="uq_assistant_request_replays_owner_key"),
    )


def downgrade() -> None:
    op.drop_table("assistant_request_replays")

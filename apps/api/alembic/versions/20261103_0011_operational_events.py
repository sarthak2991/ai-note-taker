"""Add privacy-safe internal operational event index.

Revision ID: 20261103_0011
Revises: 20261101_0010
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision = "20261103_0011"
down_revision: str | Sequence[str] | None = "20261101_0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "operational_events",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("service", sa.String(length=80), nullable=False),
        sa.Column("level", sa.String(length=20), nullable=False),
        sa.Column("message", sa.String(length=255), nullable=False),
        sa.Column("api_path", sa.String(length=512), nullable=False),
        sa.Column("method", sa.String(length=10), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("actor_email", sa.String(length=320), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_operational_events_created_at", "operational_events", ["created_at"])
    op.create_index("ix_operational_events_service_api_created", "operational_events", ["service", "api_path", "created_at"])
    op.create_index("ix_operational_events_actor_created", "operational_events", ["actor_email", "created_at"])
    op.create_index("ix_operational_events_request_id", "operational_events", ["request_id"])


def downgrade() -> None:
    op.drop_table("operational_events")

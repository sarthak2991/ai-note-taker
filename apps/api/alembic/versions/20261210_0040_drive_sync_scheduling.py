"""Persist Drive notification sync watermarks, due times, and leases."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision = "20261210_0040"
down_revision: str | Sequence[str] | None = "20261208_0039"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("drive_change_subscriptions") as batch:
        batch.add_column(
            sa.Column("processed_message_number", sa.Integer(), nullable=False, server_default="0")
        )
        batch.add_column(sa.Column("next_sync_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("last_sync_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("sync_lease_until", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("sync_lease_token", sa.String(length=36), nullable=True))
        batch.add_column(
            sa.Column("sync_attempt_count", sa.Integer(), nullable=False, server_default="0")
        )
        batch.create_index("ix_drive_change_subscriptions_next_sync_at", ["next_sync_at"])
        batch.create_index("ix_drive_change_subscriptions_sync_lease_until", ["sync_lease_until"])


def downgrade() -> None:
    with op.batch_alter_table("drive_change_subscriptions") as batch:
        batch.drop_index("ix_drive_change_subscriptions_sync_lease_until")
        batch.drop_index("ix_drive_change_subscriptions_next_sync_at")
        batch.drop_column("sync_attempt_count")
        batch.drop_column("sync_lease_until")
        batch.drop_column("sync_lease_token")
        batch.drop_column("last_sync_at")
        batch.drop_column("next_sync_at")
        batch.drop_column("processed_message_number")

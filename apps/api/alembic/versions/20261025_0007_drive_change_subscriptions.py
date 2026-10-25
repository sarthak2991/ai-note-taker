"""Persist Drive changes notification channels without mirroring Drive metadata."""

from alembic import op
import sqlalchemy as sa


revision = "20261025_0007"
down_revision = "20261025_0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "drive_change_subscriptions",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("workspace_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("channel_id", sa.String(length=64), nullable=False),
        sa.Column("resource_id", sa.String(length=255), nullable=False),
        sa.Column("channel_token", sa.String(length=255), nullable=False),
        sa.Column("expiration_at", sa.DateTime(timezone=True)),
        sa.Column("last_message_number", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("workspace_id", name="uq_drive_change_subscriptions_workspace"),
        sa.UniqueConstraint("channel_id", name="uq_drive_change_subscriptions_channel"),
    )


def downgrade() -> None:
    op.drop_table("drive_change_subscriptions")

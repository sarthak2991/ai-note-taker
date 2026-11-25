"""Add durable personal-provider quota ledgers.

Revision ID: 20261126_0022
Revises: 20261126_0021
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261126_0022"
down_revision: str | Sequence[str] | None = "20261126_0021"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "provider_quota_ledgers",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("provider", sa.String(length=50), nullable=False),
        sa.Column("credential_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("minute_started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("minute_tokens", sa.Integer(), nullable=False),
        sa.Column("minute_requests", sa.Integer(), nullable=False),
        sa.Column("quota_day", sa.Date(), nullable=False),
        sa.Column("day_tokens", sa.Integer(), nullable=False),
        sa.Column("day_requests", sa.Integer(), nullable=False),
        sa.Column("consecutive_failures", sa.Integer(), nullable=False),
        sa.Column("cooldown_until", sa.DateTime(timezone=True)),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "provider", "credential_fingerprint", name="uq_provider_quota_ledger_key"
        ),
    )
    op.create_index(
        "ix_provider_quota_ledgers_cooldown", "provider_quota_ledgers", ["cooldown_until"]
    )


def downgrade() -> None:
    op.drop_index("ix_provider_quota_ledgers_cooldown", table_name="provider_quota_ledgers")
    op.drop_table("provider_quota_ledgers")

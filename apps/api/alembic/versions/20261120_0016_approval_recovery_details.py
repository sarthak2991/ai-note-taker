"""Persist safe approval recovery details.

Revision ID: 20261120_0016
Revises: 20261120_0015
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision = "20261120_0016"
down_revision: str | Sequence[str] | None = "20261120_0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("approval_requests", sa.Column("error_code", sa.String(length=80), nullable=True))
    op.add_column("approval_requests", sa.Column("error_message", sa.String(length=255), nullable=True))


def downgrade() -> None:
    op.drop_column("approval_requests", "error_message")
    op.drop_column("approval_requests", "error_code")

"""Stage assistant update transcripts until approval writes a note.

Revision ID: 20261223_0043
Revises: 20261211_0042
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261223_0043"
down_revision: str | Sequence[str] | None = "20261211_0042"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("ai_conversations", sa.Column("pending_transcript", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("ai_conversations", "pending_transcript")

"""Persist source-chunk provenance for generated note sections.

Revision ID: 20261204_0036
Revises: 20261204_0035
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261204_0036"
down_revision: str | Sequence[str] | None = "20261204_0035"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("note_versions", sa.Column("section_sources", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("note_versions", "section_sources")

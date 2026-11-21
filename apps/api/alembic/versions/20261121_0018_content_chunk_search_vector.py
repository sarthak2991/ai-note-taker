"""Add stored full-text vectors for retrieval chunks.

Revision ID: 20261121_0018
Revises: 20261121_0017
"""

from collections.abc import Sequence

from alembic import op

revision = "20261121_0018"
down_revision: str | Sequence[str] | None = "20261121_0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE content_chunks
        ADD COLUMN search_vector tsvector GENERATED ALWAYS AS (
            to_tsvector('english'::regconfig, coalesce(search_text, ''))
        ) STORED
        """
    )
    op.execute(
        "CREATE INDEX ix_content_chunks_search_vector "
        "ON content_chunks USING gin (search_vector)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX ix_content_chunks_search_vector")
    op.execute("ALTER TABLE content_chunks DROP COLUMN search_vector")

"""Record the exact source revision represented by an extraction."""

from alembic import op
import sqlalchemy as sa


revision = "20261025_0006"
down_revision = "20261023_0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "content_extractions",
        sa.Column("source_revision_id", sa.String(length=255), nullable=True),
    )
    op.create_index(
        "ix_content_extractions_source_revision_id",
        "content_extractions",
        ["source_revision_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_content_extractions_source_revision_id", table_name="content_extractions")
    op.drop_column("content_extractions", "source_revision_id")

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("jobs", sa.Column("photo_sha256", sa.String(64), nullable=True))
    op.create_index("ix_jobs_photo_sha256", "jobs", ["photo_sha256"])
    op.create_index("ix_jobs_status_created_at", "jobs", ["status", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_jobs_status_created_at", table_name="jobs")
    op.drop_index("ix_jobs_photo_sha256", table_name="jobs")
    op.drop_column("jobs", "photo_sha256")
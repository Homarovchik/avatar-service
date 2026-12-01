"""initial schema

Revision ID: 0001
Revises:
"""
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "presets",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(100), nullable=False, unique=True),
        sa.Column("background", sa.String(200), nullable=False),
        sa.Column("outfit_prompt", sa.Text, nullable=False),
        sa.Column("negative_prompt", sa.Text, nullable=False),
        sa.Column("params", postgresql.JSONB, nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False),
    )
    op.create_table(
        "jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("preset_id", sa.Integer, sa.ForeignKey("presets.id"), nullable=False),
        sa.Column("external_ref", sa.String(36)),
        sa.Column("input_path", sa.String(500), nullable=False),
        sa.Column("output_path", sa.String(500)),
        sa.Column("similarity", sa.Float),
        sa.Column("attempts", sa.Integer, nullable=False),
        sa.Column("error", sa.Text),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_jobs_status", "jobs", ["status"])
    op.create_table(
        "generations",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("job_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("jobs.id"), nullable=False),
        sa.Column("approach", sa.String(30), nullable=False),
        sa.Column("seed", sa.Integer, nullable=False),
        sa.Column("similarity", sa.Float),
        sa.Column("output_path", sa.String(500)),
        sa.Column("duration_sec", sa.Float),
        sa.Column("vram_peak_mb", sa.Integer),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
    )
    op.create_index("ix_generations_job_id", "generations", ["job_id"])


def downgrade() -> None:
    op.drop_table("generations")
    op.drop_index("ix_jobs_status", table_name="jobs")
    op.drop_table("jobs")
    op.drop_table("presets")

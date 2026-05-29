"""alerts table + decision source column

Revision ID: b7c9d1e2f3a4
Revises: abe4aa1f1c10
Create Date: 2026-05-28 18:30:00.000000+00:00

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "b7c9d1e2f3a4"
down_revision: str | None = "abe4aa1f1c10"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_DECISION_SOURCE_VALUES = ("SCHEDULED", "ON_DEMAND")
_ALERT_TYPE_VALUES = (
    "NEW_STRONG_SIGNAL",
    "SIGNIFICANT_SCORE_CHANGE",
    "STOP_LOSS_TRIGGERED",
    "ACTION_THRESHOLD_CROSSED",
)
_ALERT_SEVERITY_VALUES = ("CRITICAL", "HIGH", "NORMAL")
_ALERT_STATUS_VALUES = (
    "PENDING",
    "SENT",
    "FAILED",
    "SKIPPED_DEDUP",
    "SKIPPED_NO_CONFIG",
)


def upgrade() -> None:
    bind = op.get_bind()

    # Create enum types explicitly so column defaults can reference them.
    # The columns use `postgresql.ENUM(..., create_type=False)` to skip the
    # auto-CREATE that would otherwise duplicate these.
    decision_source_enum = postgresql.ENUM(*_DECISION_SOURCE_VALUES, name="decision_source")
    alert_type_enum = postgresql.ENUM(*_ALERT_TYPE_VALUES, name="alert_type")
    alert_severity_enum = postgresql.ENUM(*_ALERT_SEVERITY_VALUES, name="alert_severity")
    alert_status_enum = postgresql.ENUM(*_ALERT_STATUS_VALUES, name="alert_status")
    decision_source_enum.create(bind, checkfirst=True)
    alert_type_enum.create(bind, checkfirst=True)
    alert_severity_enum.create(bind, checkfirst=True)
    alert_status_enum.create(bind, checkfirst=True)

    # ----- decisions.source -----
    op.add_column(
        "decisions",
        sa.Column(
            "source",
            postgresql.ENUM(*_DECISION_SOURCE_VALUES, name="decision_source", create_type=False),
            server_default=sa.text("'ON_DEMAND'"),
            nullable=False,
        ),
    )

    # ----- alerts -----
    op.create_table(
        "alerts",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("ticker", sa.String(length=16), nullable=False),
        sa.Column("decision_id", sa.BigInteger(), nullable=False),
        sa.Column(
            "alert_type",
            postgresql.ENUM(*_ALERT_TYPE_VALUES, name="alert_type", create_type=False),
            nullable=False,
        ),
        sa.Column(
            "severity",
            postgresql.ENUM(*_ALERT_SEVERITY_VALUES, name="alert_severity", create_type=False),
            nullable=False,
        ),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()).with_variant(sa.JSON(), "sqlite"),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column(
            "status",
            postgresql.ENUM(*_ALERT_STATUS_VALUES, name="alert_status", create_type=False),
            server_default=sa.text("'PENDING'"),
            nullable=False,
        ),
        sa.Column("telegram_message_id", sa.BigInteger(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(["decision_id"], ["decisions.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_alerts_ticker_type_created",
        "alerts",
        ["ticker", "alert_type", "created_at"],
    )
    op.create_index(
        "ix_alerts_status_created",
        "alerts",
        ["status", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_alerts_status_created", table_name="alerts")
    op.drop_index("ix_alerts_ticker_type_created", table_name="alerts")
    op.drop_table("alerts")

    op.drop_column("decisions", "source")

    bind = op.get_bind()
    postgresql.ENUM(name="alert_status").drop(bind, checkfirst=False)
    postgresql.ENUM(name="alert_severity").drop(bind, checkfirst=False)
    postgresql.ENUM(name="alert_type").drop(bind, checkfirst=False)
    postgresql.ENUM(name="decision_source").drop(bind, checkfirst=False)

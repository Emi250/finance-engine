"""initial schema

Revision ID: a1b2c3d4e5f6
Revises:
Create Date: 2026-05-25 19:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "a1b2c3d4e5f6"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # ===== Raw data =====
    op.create_table(
        "macro_indicators",
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("indicator", sa.String(64), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("value", sa.Numeric(20, 6), nullable=False),
        sa.Column(
            "fetched_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("date", "indicator", "source"),
    )

    op.create_table(
        "prices",
        sa.Column("ticker", sa.String(16), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("open", sa.Numeric(18, 6), nullable=False),
        sa.Column("high", sa.Numeric(18, 6), nullable=False),
        sa.Column("low", sa.Numeric(18, 6), nullable=False),
        sa.Column("close", sa.Numeric(18, 6), nullable=False),
        sa.Column("volume", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint("ticker", "date", "source"),
    )
    op.create_index("ix_prices_ticker_date", "prices", ["ticker", "date"])

    op.create_table(
        "insider_transactions",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("ticker", sa.String(16), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("insider_name", sa.String(128), nullable=False),
        sa.Column("role", sa.String(64), nullable=True),
        sa.Column(
            "transaction_type",
            sa.Enum("BUY", "SELL", name="insider_txn_type"),
            nullable=False,
        ),
        sa.Column("shares", sa.BigInteger(), nullable=False),
        sa.Column("price", sa.Numeric(18, 6), nullable=False),
        sa.Column("value", sa.Numeric(22, 2), nullable=False),
        sa.Column(
            "fetched_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "ticker",
            "date",
            "insider_name",
            "transaction_type",
            "shares",
            "price",
            name="uq_insider_txn_natural",
        ),
    )
    op.create_index(
        "ix_insider_txn_ticker_date", "insider_transactions", ["ticker", "date"]
    )

    op.create_table(
        "analyst_ratings",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("ticker", sa.String(16), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("firm", sa.String(128), nullable=False),
        sa.Column("analyst", sa.String(128), nullable=True),
        sa.Column(
            "action",
            sa.Enum(
                "upgrade",
                "downgrade",
                "initiate",
                "reiterate",
                name="analyst_action_type",
            ),
            nullable=False,
        ),
        sa.Column("price_target", sa.Numeric(18, 6), nullable=True),
        sa.Column("prev_target", sa.Numeric(18, 6), nullable=True),
        sa.Column("accuracy_score", sa.Numeric(6, 4), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_analyst_ratings_ticker_date", "analyst_ratings", ["ticker", "date"]
    )

    op.create_table(
        "earnings_estimates",
        sa.Column("ticker", sa.String(16), nullable=False),
        sa.Column("period", sa.String(16), nullable=False),
        sa.Column("estimate_eps", sa.Numeric(12, 4), nullable=True),
        sa.Column("actual_eps", sa.Numeric(12, 4), nullable=True),
        sa.Column(
            "revisions_up_30d",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "revisions_down_30d",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("ticker", "period"),
    )

    op.create_table(
        "news_articles",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("ticker", sa.String(16), nullable=True),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("source", sa.String(64), nullable=False),
        sa.Column("title", sa.String(512), nullable=False),
        sa.Column("url", sa.String(1024), nullable=False),
        sa.Column("sentiment_score", sa.Numeric(5, 4), nullable=True),
        sa.Column("claude_summary", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("url", name="uq_news_articles_url"),
    )
    op.create_index(
        "ix_news_articles_ticker_date", "news_articles", ["ticker", "date"]
    )

    op.create_table(
        "options_metrics",
        sa.Column("ticker", sa.String(16), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("put_call_ratio", sa.Numeric(8, 4), nullable=True),
        sa.Column("iv_rank", sa.Numeric(6, 4), nullable=True),
        sa.Column("skew_25d", sa.Numeric(8, 4), nullable=True),
        sa.Column("gex", sa.Numeric(22, 2), nullable=True),
        sa.PrimaryKeyConstraint("ticker", "date"),
    )

    op.create_table(
        "onchain_metrics",
        sa.Column("ticker", sa.String(16), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("metric", sa.String(64), nullable=False),
        sa.Column("value", sa.Numeric(24, 8), nullable=False),
        sa.PrimaryKeyConstraint("ticker", "date", "metric"),
    )

    # ===== Computed scores =====
    op.create_table(
        "layer_scores",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("ticker", sa.String(16), nullable=False),
        sa.Column(
            "layer",
            sa.Enum("macro", "selection", "timing", name="layer_type"),
            nullable=False,
        ),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("score", sa.Numeric(5, 4), nullable=False),
        sa.Column(
            "pillars_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column("regime", sa.String(32), nullable=True),
        sa.Column(
            "computed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "ticker", "layer", "date", name="uq_layer_scores_ticker_layer_date"
        ),
    )
    op.create_index(
        "ix_layer_scores_ticker_date", "layer_scores", ["ticker", "date"]
    )

    op.create_table(
        "decisions",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("ticker", sa.String(16), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("total_score", sa.Numeric(5, 4), nullable=False),
        sa.Column(
            "action",
            sa.Enum(
                "STRONG_BUY",
                "BUY",
                "ACCUMULATE",
                "HOLD",
                "TRIM",
                "SELL",
                "STRONG_SELL",
                name="action_type",
            ),
            nullable=False,
        ),
        sa.Column("position_size", sa.Numeric(6, 2), nullable=False),
        sa.Column("reasoning_md", sa.Text(), nullable=True),
        sa.Column(
            "layers_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column(
            "timing_plan_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True
        ),
        sa.Column("confidence", sa.Numeric(4, 3), nullable=True),
        sa.Column(
            "risk_overrides",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'"),
            nullable=False,
        ),
        sa.Column(
            "claude_overrides",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("ticker", "date", name="uq_decisions_ticker_date"),
    )
    op.create_index("ix_decisions_ticker_date", "decisions", ["ticker", "date"])

    # ===== Tracking =====
    op.create_table(
        "predictions_outcomes",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("decision_id", sa.BigInteger(), nullable=False),
        sa.Column("evaluated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("days_elapsed", sa.Integer(), nullable=False),
        sa.Column("return_pct", sa.Numeric(8, 4), nullable=False),
        sa.Column("vs_benchmark_pct", sa.Numeric(8, 4), nullable=False),
        sa.Column("hit", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(
            ["decision_id"], ["decisions.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "decision_id", "days_elapsed", name="uq_outcomes_decision_days"
        ),
    )
    op.create_index("ix_outcomes_decision", "predictions_outcomes", ["decision_id"])

    op.create_table(
        "analyst_accuracy",
        sa.Column("firm", sa.String(128), nullable=False),
        sa.Column("analyst", sa.String(128), nullable=False),
        sa.Column(
            "last_updated",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("hit_rate_3m", sa.Numeric(5, 4), nullable=True),
        sa.Column("hit_rate_6m", sa.Numeric(5, 4), nullable=True),
        sa.Column("hit_rate_12m", sa.Numeric(5, 4), nullable=True),
        sa.Column(
            "n_predictions",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("firm", "analyst"),
    )


def downgrade() -> None:
    # Drop tables in reverse dependency order
    op.drop_table("analyst_accuracy")

    op.drop_index("ix_outcomes_decision", table_name="predictions_outcomes")
    op.drop_table("predictions_outcomes")

    op.drop_index("ix_decisions_ticker_date", table_name="decisions")
    op.drop_table("decisions")

    op.drop_index("ix_layer_scores_ticker_date", table_name="layer_scores")
    op.drop_table("layer_scores")

    op.drop_table("onchain_metrics")
    op.drop_table("options_metrics")

    op.drop_index("ix_news_articles_ticker_date", table_name="news_articles")
    op.drop_table("news_articles")

    op.drop_table("earnings_estimates")

    op.drop_index("ix_analyst_ratings_ticker_date", table_name="analyst_ratings")
    op.drop_table("analyst_ratings")

    op.drop_index("ix_insider_txn_ticker_date", table_name="insider_transactions")
    op.drop_table("insider_transactions")

    op.drop_index("ix_prices_ticker_date", table_name="prices")
    op.drop_table("prices")

    op.drop_table("macro_indicators")

    # Drop Postgres ENUM types (after all tables referencing them are gone)
    bind = op.get_bind()
    postgresql.ENUM(name="action_type").drop(bind, checkfirst=False)
    postgresql.ENUM(name="layer_type").drop(bind, checkfirst=False)
    postgresql.ENUM(name="analyst_action_type").drop(bind, checkfirst=False)
    postgresql.ENUM(name="insider_txn_type").drop(bind, checkfirst=False)

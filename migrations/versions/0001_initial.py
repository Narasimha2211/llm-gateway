"""Initial schema: teams, api_keys, model_pricing, partitioned request_logs, team_spend_daily, admin_audit_log.

Revision ID: 0001
Revises:
Create Date: 2026-12-21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

REQUEST_STATUSES = (
    "success",
    "upstream_error",
    "rate_limited",
    "budget_exceeded",
    "client_error",
    "client_disconnect",
    "partial_stream",
)

# Creates the current month's partition plus `months_ahead` future ones (idempotent, UTC month bounds).
# Called here and periodically by the gateway so inserts always land in a real monthly partition; the
# DEFAULT partition is only a safety net. NOTE: a month's partition cannot be created while the DEFAULT
# partition holds rows for that month, so keep this running ahead of time.
ENSURE_PARTITIONS_FN = """
CREATE OR REPLACE FUNCTION ensure_request_log_partitions(months_ahead integer DEFAULT 3)
RETURNS integer
LANGUAGE plpgsql
AS $$
DECLARE
    start_month date := date_trunc('month', now() AT TIME ZONE 'UTC')::date;
    m date;
    part_name text;
    created integer := 0;
BEGIN
    FOR i IN 0..months_ahead LOOP
        m := (start_month + make_interval(months => i))::date;
        part_name := format('request_logs_%s', to_char(m, 'YYYYMM'));
        IF to_regclass(part_name) IS NULL THEN
            EXECUTE format(
                'CREATE TABLE %I PARTITION OF request_logs FOR VALUES FROM (%L) TO (%L)',
                part_name,
                m::timestamp AT TIME ZONE 'UTC',
                (m + interval '1 month')::timestamp AT TIME ZONE 'UTC'
            );
            created := created + 1;
        END IF;
    END LOOP;
    RETURN created;
END
$$;
"""


def upgrade() -> None:
    # Requires PostgreSQL >= 13 (built-in gen_random_uuid(), no extension / superuser needed).
    op.create_table(
        "teams",
        sa.Column("id", pg.UUID(as_uuid=True), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("rpm_limit", sa.Integer(), server_default=sa.text("60"), nullable=False),
        sa.Column("tpm_limit", sa.Integer(), server_default=sa.text("100000"), nullable=False),
        sa.Column("daily_budget_usd", sa.Numeric(12, 4), nullable=True),
        sa.Column("monthly_budget_usd", sa.Numeric(12, 4), nullable=True),
        sa.Column("allowed_models", pg.ARRAY(sa.Text()), nullable=True),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_teams"),
        sa.UniqueConstraint("name", name="uq_teams_name"),
        sa.CheckConstraint("rpm_limit >= 0", name="ck_teams_rpm_limit_non_negative"),
        sa.CheckConstraint("tpm_limit >= 0", name="ck_teams_tpm_limit_non_negative"),
        sa.CheckConstraint(
            "daily_budget_usd IS NULL OR daily_budget_usd >= 0", name="ck_teams_daily_budget_non_negative"
        ),
        sa.CheckConstraint(
            "monthly_budget_usd IS NULL OR monthly_budget_usd >= 0",
            name="ck_teams_monthly_budget_non_negative",
        ),
    )

    op.create_table(
        "api_keys",
        sa.Column("id", pg.UUID(as_uuid=True), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("team_id", pg.UUID(as_uuid=True), nullable=False),
        sa.Column("key_prefix", sa.Text(), nullable=False),
        sa.Column("key_hash", sa.LargeBinary(), nullable=False),
        sa.Column("name", sa.Text(), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_api_keys"),
        sa.ForeignKeyConstraint(
            ["team_id"], ["teams.id"], name="fk_api_keys_team_id_teams", ondelete="CASCADE"
        ),
        sa.UniqueConstraint("key_hash", name="uq_api_keys_key_hash"),
        sa.CheckConstraint("octet_length(key_hash) = 32", name="ck_api_keys_key_hash_is_sha256"),
    )
    op.create_index("ix_api_keys_team_id", "api_keys", ["team_id"])

    op.create_table(
        "model_pricing",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("input_per_mtok_usd", sa.Numeric(12, 6), nullable=False),
        sa.Column("output_per_mtok_usd", sa.Numeric(12, 6), nullable=False),
        sa.Column("context_window", sa.Integer(), nullable=False),
        sa.Column("effective_from", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_model_pricing"),
        sa.UniqueConstraint(
            "provider", "model", "effective_from", name="uq_model_pricing_provider_model_effective_from"
        ),
        sa.CheckConstraint("input_per_mtok_usd >= 0", name="ck_model_pricing_input_price_non_negative"),
        sa.CheckConstraint("output_per_mtok_usd >= 0", name="ck_model_pricing_output_price_non_negative"),
        sa.CheckConstraint("context_window > 0", name="ck_model_pricing_context_window_positive"),
        sa.CheckConstraint(
            "provider IN ('openai', 'anthropic', 'ollama')", name="ck_model_pricing_known_provider"
        ),
    )

    op.create_table(
        "request_logs",
        sa.Column("id", pg.UUID(as_uuid=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("request_id", sa.Text(), nullable=False),
        sa.Column("team_id", pg.UUID(as_uuid=True), nullable=False),
        sa.Column("api_key_id", pg.UUID(as_uuid=True), nullable=False),
        sa.Column("requested_model", sa.Text(), nullable=False),
        sa.Column("served_provider", sa.Text(), nullable=True),
        sa.Column("served_model", sa.Text(), nullable=True),
        sa.Column("is_stream", sa.Boolean(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("http_status", sa.SmallInteger(), nullable=False),
        sa.Column("attempts", pg.JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.Column("fallback_count", sa.SmallInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("usage_source", sa.Text(), nullable=True),
        sa.Column("cost_usd", sa.Numeric(14, 8), nullable=True),
        sa.Column("ttft_ms", sa.Integer(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id", "created_at", name="pk_request_logs"),
        sa.CheckConstraint(
            "status IN (" + ", ".join(f"'{s}'" for s in REQUEST_STATUSES) + ")",
            name="ck_request_logs_known_status",
        ),
        postgresql_partition_by="RANGE (created_at)",
    )
    # Indexes on a partitioned parent propagate to every partition (PG 11+).
    op.create_index(
        "ix_request_logs_team_id_created_at", "request_logs", ["team_id", sa.text("created_at DESC")]
    )
    op.create_index("ix_request_logs_request_id", "request_logs", ["request_id"])
    op.execute("CREATE TABLE request_logs_default PARTITION OF request_logs DEFAULT")
    op.execute(ENSURE_PARTITIONS_FN)
    op.execute("SELECT ensure_request_log_partitions(3)")

    op.create_table(
        "team_spend_daily",
        sa.Column("team_id", pg.UUID(as_uuid=True), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("cost_usd", sa.Numeric(14, 8), server_default=sa.text("0"), nullable=False),
        sa.Column("prompt_tokens", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("completion_tokens", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("request_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.PrimaryKeyConstraint("team_id", "day", name="pk_team_spend_daily"),
        sa.ForeignKeyConstraint(
            ["team_id"], ["teams.id"], name="fk_team_spend_daily_team_id_teams", ondelete="CASCADE"
        ),
    )

    op.create_table(
        "admin_audit_log",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("actor", sa.Text(), nullable=False),
        sa.Column("action", sa.Text(), nullable=False),
        sa.Column("entity", sa.Text(), nullable=False),
        sa.Column("entity_id", sa.Text(), nullable=True),
        sa.Column("diff", pg.JSONB(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_admin_audit_log"),
    )
    op.create_index("ix_admin_audit_log_entity", "admin_audit_log", ["entity", "entity_id"])


def downgrade() -> None:
    op.drop_table("admin_audit_log")
    op.drop_table("team_spend_daily")
    op.drop_table("request_logs")  # drops all partitions with it
    op.execute("DROP FUNCTION IF EXISTS ensure_request_log_partitions(integer)")
    op.drop_table("model_pricing")
    op.drop_table("api_keys")
    op.drop_table("teams")

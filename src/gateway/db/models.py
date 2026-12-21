"""SQLAlchemy 2.0 ORM models.

Money columns are ``NUMERIC`` mapped to ``Decimal`` (never float). ``request_logs`` is range-partitioned by
month on ``created_at``; partitions are created by the ``ensure_request_log_partitions()`` SQL function
defined in the initial migration.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    Numeric,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Deterministic constraint names so Alembic migrations are stable and reviewable.
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

USD_BUDGET = Numeric(12, 4, asdecimal=True)
USD_PRICE = Numeric(12, 6, asdecimal=True)
USD_COST = Numeric(14, 8, asdecimal=True)

REQUEST_STATUSES = (
    "success",
    "upstream_error",
    "rate_limited",
    "budget_exceeded",
    "client_error",
    "client_disconnect",
    "partial_stream",
)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()"))


def _created_at() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class Team(Base):
    __tablename__ = "teams"
    __table_args__ = (
        CheckConstraint("rpm_limit >= 0", name="rpm_limit_non_negative"),
        CheckConstraint("tpm_limit >= 0", name="tpm_limit_non_negative"),
        CheckConstraint(
            "daily_budget_usd IS NULL OR daily_budget_usd >= 0", name="daily_budget_non_negative"
        ),
        CheckConstraint(
            "monthly_budget_usd IS NULL OR monthly_budget_usd >= 0", name="monthly_budget_non_negative"
        ),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    rpm_limit: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("60"))
    tpm_limit: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("100000"))
    # NULL = unlimited
    daily_budget_usd: Mapped[Decimal | None] = mapped_column(USD_BUDGET)
    monthly_budget_usd: Mapped[Decimal | None] = mapped_column(USD_BUDGET)
    # NULL = every alias allowed
    allowed_models: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    api_keys: Mapped[list[ApiKey]] = relationship(back_populates="team", cascade="all, delete-orphan")


class ApiKey(Base):
    __tablename__ = "api_keys"
    __table_args__ = (
        CheckConstraint("octet_length(key_hash) = 32", name="key_hash_is_sha256"),
        Index("ix_api_keys_team_id", "team_id"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    team_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("teams.id", ondelete="CASCADE"), nullable=False
    )
    key_prefix: Mapped[str] = mapped_column(Text, nullable=False)  # e.g. "sk-gw-ab12", display only
    key_hash: Mapped[bytes] = mapped_column(LargeBinary, nullable=False, unique=True)  # SHA-256(raw key)
    name: Mapped[str | None] = mapped_column(Text)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _created_at()

    team: Mapped[Team] = relationship(back_populates="api_keys")


class ModelPricing(Base):
    """Price history per provider-native model. The row with the latest ``effective_from <= now()`` wins."""

    __tablename__ = "model_pricing"
    __table_args__ = (
        UniqueConstraint("provider", "model", "effective_from"),
        CheckConstraint("input_per_mtok_usd >= 0", name="input_price_non_negative"),
        CheckConstraint("output_per_mtok_usd >= 0", name="output_price_non_negative"),
        CheckConstraint("context_window > 0", name="context_window_positive"),
        CheckConstraint("provider IN ('openai', 'anthropic', 'ollama')", name="known_provider"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    input_per_mtok_usd: Mapped[Decimal] = mapped_column(USD_PRICE, nullable=False)
    output_per_mtok_usd: Mapped[Decimal] = mapped_column(USD_PRICE, nullable=False)
    context_window: Mapped[int] = mapped_column(Integer, nullable=False)
    effective_from: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class RequestLog(Base):
    """Append-only request/audit log. Partitioned by month; PK must include the partition key."""

    __tablename__ = "request_logs"
    __table_args__ = (
        Index("ix_request_logs_team_id_created_at", "team_id", text("created_at DESC")),
        Index("ix_request_logs_request_id", "request_id"),
        CheckConstraint(
            "status IN (" + ", ".join(f"'{s}'" for s in REQUEST_STATUSES) + ")", name="known_status"
        ),
        {"postgresql_partition_by": "RANGE (created_at)"},
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    request_id: Mapped[str] = mapped_column(Text, nullable=False)
    # No FKs on the partitioned log: keeps inserts cheap and logs survive team deletion.
    team_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    api_key_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    requested_model: Mapped[str] = mapped_column(Text, nullable=False)
    served_provider: Mapped[str | None] = mapped_column(Text)
    served_model: Mapped[str | None] = mapped_column(Text)
    is_stream: Mapped[bool] = mapped_column(Boolean, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    http_status: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    attempts: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    fallback_count: Mapped[int] = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    usage_source: Mapped[str | None] = mapped_column(Text)  # 'provider' | 'estimated'
    cost_usd: Mapped[Decimal | None] = mapped_column(USD_COST)
    ttft_ms: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    error_message: Mapped[str | None] = mapped_column(Text)


class TeamSpendDaily(Base):
    """Durable spend rollup; source of truth for rehydrating Redis budget counters."""

    __tablename__ = "team_spend_daily"

    team_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("teams.id", ondelete="CASCADE"), primary_key=True
    )
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    cost_usd: Mapped[Decimal] = mapped_column(USD_COST, nullable=False, server_default=text("0"))
    prompt_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    completion_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    request_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))


class AdminAuditLog(Base):
    """Who changed keys / limits / pricing, and how."""

    __tablename__ = "admin_audit_log"
    __table_args__ = (Index("ix_admin_audit_log_entity", "entity", "entity_id"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(Text, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    entity: Mapped[str] = mapped_column(Text, nullable=False)
    entity_id: Mapped[str | None] = mapped_column(Text)
    diff: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = _created_at()

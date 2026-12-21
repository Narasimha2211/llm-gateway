"""Internal (non-wire) types shared across layers."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any


@dataclass(frozen=True, slots=True)
class Target:
    """One hop of a fallback chain: a provider and its native model id."""

    provider: str
    model: str


@dataclass(frozen=True, slots=True)
class TeamContext:
    """What an authenticated API key resolves to. Cached in Redis as JSON (money kept as strings)."""

    team_id: uuid.UUID
    team_name: str
    api_key_id: uuid.UUID
    rpm_limit: int
    tpm_limit: int
    daily_budget_usd: Decimal | None = None
    monthly_budget_usd: Decimal | None = None
    allowed_models: tuple[str, ...] | None = None

    def allows(self, alias: str) -> bool:
        return self.allowed_models is None or alias in self.allowed_models

    def to_json(self) -> str:
        return json.dumps(
            {
                "team_id": str(self.team_id),
                "team_name": self.team_name,
                "api_key_id": str(self.api_key_id),
                "rpm_limit": self.rpm_limit,
                "tpm_limit": self.tpm_limit,
                "daily_budget_usd": None if self.daily_budget_usd is None else str(self.daily_budget_usd),
                "monthly_budget_usd": None
                if self.monthly_budget_usd is None
                else str(self.monthly_budget_usd),
                "allowed_models": None if self.allowed_models is None else list(self.allowed_models),
            }
        )

    @classmethod
    def from_json(cls, raw: str) -> TeamContext:
        d = json.loads(raw)
        return cls(
            team_id=uuid.UUID(d["team_id"]),
            team_name=d["team_name"],
            api_key_id=uuid.UUID(d["api_key_id"]),
            rpm_limit=int(d["rpm_limit"]),
            tpm_limit=int(d["tpm_limit"]),
            daily_budget_usd=None if d["daily_budget_usd"] is None else Decimal(d["daily_budget_usd"]),
            monthly_budget_usd=None if d["monthly_budget_usd"] is None else Decimal(d["monthly_budget_usd"]),
            allowed_models=None if d["allowed_models"] is None else tuple(d["allowed_models"]),
        )


@dataclass(slots=True)
class AttemptRecord:
    """One entry of ``request_logs.attempts``."""

    provider: str
    model: str
    # success | error | error_mid_stream | skipped_breaker | skipped_unsupported | skipped_context |
    # skipped_unconfigured
    outcome: str
    retry_n: int = 0
    latency_ms: int = 0
    status_code: int | None = None
    error_kind: str | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(slots=True)
class RequestRecord:
    """Everything the audit writer persists for one request (mirrors ``request_logs``)."""

    id: uuid.UUID
    created_at: datetime
    request_id: str
    team_id: uuid.UUID
    api_key_id: uuid.UUID
    requested_model: str
    is_stream: bool
    status: str = "success"
    http_status: int = 200
    served_provider: str | None = None
    served_model: str | None = None
    attempts: list[AttemptRecord] = field(default_factory=list)
    fallback_count: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    usage_source: str | None = None
    cost_usd: Decimal | None = None
    ttft_ms: int | None = None
    latency_ms: int | None = None
    error_message: str | None = None
    error_code: str | None = None  # gateway error code (metrics label); not persisted

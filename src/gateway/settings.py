"""Gateway configuration, loaded from environment variables (prefix ``GW_``) and an optional ``.env`` file."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class FailMode(StrEnum):
    """Behaviour when Redis (rate limits / budgets / breakers) is unreachable."""

    CLOSED = "closed"  # reject: never overspend a budget
    OPEN = "open"  # allow: availability over enforcement


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GW_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    env: str = "dev"
    log_level: str = "INFO"

    # --- infrastructure ---
    database_url: str = "postgresql+asyncpg://gateway:gateway@localhost:5432/gateway"
    db_pool_size: int = Field(default=10, ge=1)
    db_max_overflow: int = Field(default=10, ge=0)
    redis_url: str = "redis://localhost:6379/0"
    redis_max_connections: int = Field(default=100, ge=1)
    fail_mode: FailMode = FailMode.CLOSED

    # --- admin API ---
    admin_token: SecretStr = SecretStr("")

    # --- providers ---
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: SecretStr = SecretStr("")
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_version: str = "2023-06-01"
    ollama_base_url: str = "http://localhost:11434"

    # Upstream HTTP: pooled httpx clients per provider, used round-robin (see providers/base.py).
    upstream_pool_shards: int = Field(default=8, ge=1, le=64)

    # --- timeouts (seconds) ---
    connect_timeout_s: float = Field(default=5.0, gt=0)
    ttft_timeout_s: float = Field(default=30.0, gt=0)
    ollama_ttft_timeout_s: float = Field(default=120.0, gt=0)  # local model cold start
    stream_idle_timeout_s: float = Field(default=60.0, gt=0)
    request_deadline_s: float = Field(default=120.0, gt=0)

    # --- retries ---
    retry_max_attempts: int = Field(default=3, ge=1)
    retry_base_delay_ms: int = Field(default=200, ge=0)
    retry_max_delay_ms: int = Field(default=5000, ge=0)

    # --- circuit breaker ---
    cb_failure_threshold: int = Field(default=5, ge=1)
    cb_window_ms: int = Field(default=30_000, ge=1)
    cb_base_cooldown_ms: int = Field(default=15_000, ge=1)
    cb_max_cooldown_ms: int = Field(default=120_000, ge=1)
    cb_half_open_max_probes: int = Field(default=1, ge=1)
    cb_probe_timeout_ms: int = Field(default=30_000, ge=1)

    # --- accounting ---
    # Decimal, not float: this multiplies token counts that feed cost reservations.
    estimate_safety_factor: Decimal = Field(default=Decimal("1.1"), ge=Decimal("1"))
    default_max_completion_tokens: int = Field(default=1024, ge=1)
    reservation_ttl_s: int = Field(default=600, ge=1)
    # tiktoken (accurate; needs its encoding cached/baked) | heuristic (~4 bytes/token, no deps)
    tokenizer: Literal["tiktoken", "heuristic"] = "tiktoken"

    # --- streaming ---
    sse_keepalive_s: float = Field(default=15.0, gt=0)

    # --- audit writer ---
    audit_queue_max: int = Field(default=10_000, ge=1)
    audit_batch_size: int = Field(default=200, ge=1)
    audit_flush_interval_s: float = Field(default=1.0, gt=0)
    log_payloads: bool = False
    audit_shutdown_timeout_s: float = Field(default=10.0, gt=0)

    # --- maintenance ---
    pricing_refresh_s: float = Field(default=60.0, gt=0)
    budget_sync_s: float = Field(default=300.0, gt=0)

    # --- config files ---
    routing_config_path: Path = Path("config/routing.yaml")
    pricing_config_path: Path = Path("config/pricing.yaml")

    # --- observability ---
    otel_exporter_otlp_endpoint: str = ""
    otel_service_name: str = "llm-gateway"
    log_json: bool = True
    metrics_token: SecretStr = SecretStr("")  # empty = /metrics unauthenticated (private network)

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if self.retry_max_delay_ms < self.retry_base_delay_ms:
            raise ValueError("retry_max_delay_ms must be >= retry_base_delay_ms")
        if self.cb_max_cooldown_ms < self.cb_base_cooldown_ms:
            raise ValueError("cb_max_cooldown_ms must be >= cb_base_cooldown_ms")
        if self.env != "dev" and not self.admin_token.get_secret_value():
            raise ValueError("GW_ADMIN_TOKEN must be set outside dev")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

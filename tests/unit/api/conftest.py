from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import fakeredis
import httpx
import pytest
from pydantic import SecretStr
from redis.asyncio import Redis

from gateway.accounting.pricing import PricingTable
from gateway.accounting.tokenizer import HeuristicCounter
from gateway.api.auth import CachedKeyStore, MemoryKeyStore
from gateway.api.deps import AppState
from gateway.limits.admission import AdmissionController
from gateway.limits.estimator import Estimator
from gateway.logging.audit_writer import MemoryAuditSink
from gateway.main import create_app
from gateway.observability.metrics import Metrics
from gateway.redis_client import ScriptRegistry
from gateway.routing.circuit_breaker import BreakerConfig, CircuitBreaker
from gateway.routing.config import RoutingConfig
from gateway.routing.retry import RetryPolicy
from gateway.routing.router import Router
from gateway.schemas.internal import TeamContext
from gateway.settings import FailMode, Settings
from tests.fakes import FakeProvider

ROOT = Path(__file__).resolve().parents[3]
KEY = "sk-gw-test-key-000000000000000000000000000"
ADMIN = "admin-secret-token"


@dataclass
class Gateway:
    client: httpx.AsyncClient
    state: AppState
    redis: Redis
    providers: dict[str, FakeProvider]
    audit: MemoryAuditSink
    keys: MemoryKeyStore
    team: TeamContext
    sleeps: list[float]

    def add_team(self, raw_key: str, **kw: object) -> TeamContext:
        ctx = TeamContext(
            team_id=uuid.uuid4(),
            team_name="t",
            api_key_id=uuid.uuid4(),
            **{"rpm_limit": 1000, "tpm_limit": 10_000_000, **kw},  # type: ignore[arg-type]
        )
        self.keys.add(raw_key, ctx)
        return ctx

    async def spend(self, team: TeamContext | None = None) -> int:
        day, _ = await self.state.admission.spend_micro((team or self.team).team_id)
        return day

    def auth(self, key: str = KEY) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}"}

    async def chat(self, key: str = KEY, **body: object) -> httpx.Response:
        body.setdefault("model", "gpt-4o")
        body.setdefault("messages", [{"role": "user", "content": "hi there"}])
        return await self.client.post("/v1/chat/completions", json=body, headers=self.auth(key))


def build_state(
    redis: Redis,
    providers: dict[str, FakeProvider],
    keys: MemoryKeyStore,
    audit: MemoryAuditSink,
    sleeps: list[float],
    **settings_kw: object,
) -> AppState:
    settings = Settings(_env_file=None, admin_token=SecretStr(ADMIN), sse_keepalive_s=5, **settings_kw)  # type: ignore[call-arg, arg-type]
    metrics = Metrics()
    scripts = ScriptRegistry.from_package(on_reload=metrics.script_reloaded)
    pricing = PricingTable.from_yaml(ROOT / "config/pricing.yaml")
    estimator = Estimator(
        HeuristicCounter(), pricing, safety_factor=Decimal("1.1"), default_max_completion_tokens=100
    )
    breaker = CircuitBreaker(
        redis, scripts, BreakerConfig(failure_threshold=5), on_transition=metrics.circuit_transition
    )
    metrics.init_providers(providers)

    async def sleep(s: float) -> None:
        sleeps.append(s)

    return AppState(
        settings=settings,
        redis=redis,
        keys=CachedKeyStore(redis, keys),
        routing=RoutingConfig.from_yaml(ROOT / "config/routing.yaml"),
        pricing=pricing,
        estimator=estimator,
        admission=AdmissionController(redis, scripts, fail_mode=FailMode.CLOSED, reservation_ttl_s=600),
        breaker=breaker,
        router=Router(providers, breaker, RetryPolicy(3, 0.01, 1.0), estimator, sleep=sleep),
        audit=audit,
        provider_names=tuple(providers),
        metrics=metrics,
    )


@pytest.fixture
async def gw() -> AsyncIterator[Gateway]:
    redis: Redis = fakeredis.FakeAsyncRedis(server=fakeredis.FakeServer(), decode_responses=True)
    providers = {n: FakeProvider(n) for n in ("openai", "anthropic", "ollama")}
    keys, audit, sleeps = MemoryKeyStore(), MemoryAuditSink(), []
    state = build_state(redis, providers, keys, audit, sleeps)
    app = create_app(state=state)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as client:
        g = Gateway(client, state, redis, providers, audit, keys, None, sleeps)  # type: ignore[arg-type]
        g.team = g.add_team(KEY)
        yield g
    await redis.aclose()

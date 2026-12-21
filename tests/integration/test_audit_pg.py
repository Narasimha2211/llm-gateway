"""Audit persistence, spend rollup and Redis budget rehydration against real PostgreSQL."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import fakeredis
import httpx
import pytest
from redis.asyncio import Redis
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.api.auth import hash_key
from gateway.db import repositories as repo
from gateway.db.models import ApiKey, RequestLog, TeamSpendDaily
from gateway.db.session import create_engine, create_session_factory
from gateway.logging.audit_writer import AuditWriter, PostgresAuditStore
from gateway.main import create_app
from gateway.maintenance import sync_budgets
from gateway.observability.metrics import Metrics
from gateway.redis_client import ScriptRegistry
from gateway.redis_keys import team_keys
from gateway.schemas.internal import AttemptRecord, RequestRecord
from gateway.settings import Settings
from tests.fakes import FakeProvider, completion
from tests.unit.api.conftest import build_state

pytestmark = pytest.mark.integration


@dataclass
class Db:
    sessions: async_sessionmaker[AsyncSession]
    team_id: uuid.UUID
    key_id: uuid.UUID


@pytest.fixture
async def db(database_url: str) -> AsyncIterator[Db]:
    engine = create_engine(Settings(_env_file=None, database_url=database_url))  # type: ignore[call-arg]
    sessions = create_session_factory(engine)
    async with sessions() as s, s.begin():
        team = await repo.create_team(s, name=f"audit-{uuid.uuid4().hex[:8]}")
        key = await repo.create_key(
            s,
            team.id,
            key_hash=hash_key(f"sk-gw-{uuid.uuid4().hex}"),
            key_prefix="sk-gw-xx",
            name=None,
            expires_at=None,
        )
        team_id, key_id = team.id, key.id
    yield Db(sessions, team_id, key_id)
    await engine.dispose()


def rec(db: Db, cost: str | None, at: datetime, **kw: object) -> RequestRecord:
    return RequestRecord(
        id=uuid.uuid4(),
        created_at=at,
        request_id=f"req_{uuid.uuid4().hex}",
        team_id=db.team_id,
        api_key_id=db.key_id,
        requested_model="gpt-4o",
        is_stream=False,
        served_provider="openai" if cost else None,
        served_model="gpt-4o" if cost else None,
        prompt_tokens=10 if cost else None,
        completion_tokens=5 if cost else None,
        cost_usd=None if cost is None else Decimal(cost),
        attempts=[AttemptRecord("openai", "gpt-4o", "success", latency_ms=12)],
        **kw,  # type: ignore[arg-type]
    )


async def test_store_writes_logs_rolls_up_spend_and_touches_key(db: Db) -> None:
    store = PostgresAuditStore(db.sessions)
    t0 = datetime.now(UTC).replace(microsecond=0)
    await store.write(
        [
            rec(db, "0.001", t0),
            rec(db, "0.002", t0 + timedelta(seconds=1)),
            rec(db, None, t0, status="rate_limited", http_status=429),
        ]
    )
    await store.write([rec(db, "0.000004", t0 - timedelta(seconds=30))])  # older: must not lower last_used

    async with db.sessions() as s:
        logs = (await s.execute(select(RequestLog).where(RequestLog.team_id == db.team_id))).scalars().all()
        spend = (
            await s.execute(select(TeamSpendDaily).where(TeamSpendDaily.team_id == db.team_id))
        ).scalar_one()
        key = await s.get(ApiKey, db.key_id)

    assert len(logs) == 4
    ok = next(r for r in logs if r.cost_usd == Decimal("0.002"))
    assert ok.attempts == [
        {"provider": "openai", "model": "gpt-4o", "outcome": "success", "retry_n": 0, "latency_ms": 12}
    ]
    assert (spend.day, spend.cost_usd, spend.request_count) == (t0.date(), Decimal("0.003004"), 3)
    assert (spend.prompt_tokens, spend.completion_tokens) == (30, 15)
    assert key is not None and key.last_used_at == t0 + timedelta(seconds=1)


async def test_failed_batch_is_atomic(db: Db) -> None:
    """A bad row rolls back the whole batch: spend is never counted without its log rows (so a retry
    can't double-count)."""
    store = PostgresAuditStore(db.sessions)
    good = rec(db, "0.5", datetime.now(UTC))
    dup = rec(db, "0.5", good.created_at)
    dup.id = good.id  # primary-key collision
    with pytest.raises(Exception):  # noqa: B017
        await store.write([good, dup])
    async with db.sessions() as s:
        n = await s.scalar(
            select(func.count()).select_from(TeamSpendDaily).where(TeamSpendDaily.team_id == db.team_id)
        )
    assert n == 0


async def test_sync_budgets_rehydrates_lost_redis_counters(db: Db) -> None:
    now = datetime(2026, 12, 21, 15, 0, tzinfo=UTC)
    async with db.sessions() as s, s.begin():
        for day, cost in [
            (date(2026, 12, 21), "1.25"),
            (date(2026, 12, 3), "2.00"),
            (date(2026, 11, 30), "9.00"),
        ]:
            s.add(TeamSpendDaily(team_id=db.team_id, day=day, cost_usd=Decimal(cost), request_count=1))

    redis: Redis = fakeredis.FakeAsyncRedis(server=fakeredis.FakeServer(), decode_responses=True)
    scripts = ScriptRegistry.from_package()
    keys = team_keys(db.team_id, now)

    res = await sync_budgets(redis, scripts, db.sessions, now)
    assert res.teams >= 1
    assert await redis.get(keys.budget_day) == "1250000"
    assert await redis.get(keys.budget_month) == "3250000"  # November excluded

    again = await sync_budgets(redis, scripts, db.sessions, now)
    assert (again.raised_day_micro, again.raised_month_micro) == (0, 0)
    await redis.aclose()


async def test_app_requests_land_in_postgres_via_writer(db: Db) -> None:
    redis: Redis = fakeredis.FakeAsyncRedis(server=fakeredis.FakeServer(), decode_responses=True)
    providers = {
        n: FakeProvider(n, complete_script=[completion(prompt=7, completion_tokens=3)])
        for n in ("openai", "anthropic", "ollama")
    }
    from gateway.api.auth import MemoryKeyStore
    from gateway.schemas.internal import TeamContext

    keys = MemoryKeyStore()
    keys.add("sk-gw-pgtest", TeamContext(db.team_id, "audit", db.key_id, 100, 1_000_000))
    metrics = Metrics()
    writer = AuditWriter(PostgresAuditStore(db.sessions), metrics, batch_size=10, flush_interval_s=0.05)
    state = build_state(redis, providers, keys, writer, [])  # type: ignore[arg-type]
    state.metrics = metrics
    writer.start()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(state=state)), base_url="http://gw"
    ) as c:
        for _ in range(3):
            r = await c.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-gw-pgtest"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 200
    await writer.stop()

    async with db.sessions() as s:
        n = await s.scalar(
            select(func.count()).select_from(RequestLog).where(RequestLog.team_id == db.team_id)
        )
        spend = await s.scalar(select(TeamSpendDaily.cost_usd).where(TeamSpendDaily.team_id == db.team_id))
    assert n == 3
    day_micro = int(await redis.get(team_keys(db.team_id).budget_day) or 0)
    # Durable spend equals what Redis charged (Redis rounds each request up to whole micro-USD).
    assert spend is not None and day_micro == 3 * int(
        (spend / 3 * 1_000_000).to_integral_value(rounding="ROUND_CEILING")
    )
    assert metrics.audit_written._value.get() == 3
    await redis.aclose()

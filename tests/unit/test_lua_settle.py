from __future__ import annotations

import pytest
from redis.asyncio import Redis

from gateway.redis_client import ScriptRegistry

from .lua_harness import LuaHarness

TPM = 10_000


@pytest.fixture
def lua(redis: Redis, scripts: ScriptRegistry) -> LuaHarness:
    return LuaHarness(redis, scripts)


async def test_overestimate_is_refunded(lua: LuaHarness) -> None:
    await lua.admit("r1", tpm=TPM, tokens=1_000, cost=5_000)
    before = await lua.bucket_tokens(lua.keys.tpm)

    res = await lua.settle("r1", tokens=400, cost=2_000, tpm=TPM)

    assert (res.settled, res.delta_tokens, res.delta_cost_micro) == (True, -600, -3_000)
    assert await lua.spend(lua.keys.budget_day) == 2_000
    assert await lua.spend(lua.keys.budget_month) == 2_000
    assert await lua.bucket_tokens(lua.keys.tpm) == pytest.approx(before + 600, abs=5)
    assert not await lua.r.exists(lua.keys.reservation("r1"))


async def test_underestimate_is_charged(lua: LuaHarness) -> None:
    await lua.admit("r1", tpm=TPM, tokens=1_000, cost=5_000)
    before = await lua.bucket_tokens(lua.keys.tpm)

    res = await lua.settle("r1", tokens=1_500, cost=8_000, tpm=TPM)

    assert (res.delta_tokens, res.delta_cost_micro) == (500, 3_000)
    assert await lua.spend(lua.keys.budget_day) == 8_000
    assert await lua.bucket_tokens(lua.keys.tpm) == pytest.approx(before - 500, abs=5)


async def test_settle_is_idempotent(lua: LuaHarness) -> None:
    await lua.admit("r1", cost=5_000)
    assert (await lua.settle("r1", tokens=10, cost=1_000)).settled

    again = await lua.settle("r1", tokens=10, cost=1_000)

    assert (again.settled, again.delta_tokens, again.delta_cost_micro) == (False, 0, 0)
    assert await lua.spend(lua.keys.budget_day) == 1_000


async def test_missing_reservation_changes_nothing(lua: LuaHarness) -> None:
    res = await lua.settle("never-admitted", tokens=10, cost=10)
    assert not res.settled
    assert await lua.spend(lua.keys.budget_day) == 0


async def test_total_upstream_failure_refunds_cost_but_not_rpm(lua: LuaHarness) -> None:
    await lua.admit("r1", rpm=60, cost=5_000)

    await lua.settle("r1", tokens=0, cost=0)

    assert await lua.spend(lua.keys.budget_day) == 0
    assert await lua.bucket_tokens(lua.keys.rpm) == pytest.approx(59, abs=0.1)


async def test_refund_is_capped_at_bucket_size(lua: LuaHarness) -> None:
    await lua.admit("r1", tpm=1_000, tokens=100)
    await lua.age(lua.keys.tpm, "ts", 60_000)  # bucket has fully refilled since admit

    await lua.settle("r1", tokens=0, cost=0, tpm=1_000)

    assert await lua.bucket_tokens(lua.keys.tpm) == 1_000


async def test_overage_after_bucket_expired_still_creates_debt(lua: LuaHarness) -> None:
    await lua.admit("r1", tpm=1_000, tokens=100)
    await lua.r.delete(lua.keys.tpm)  # expired = full

    await lua.settle("r1", tokens=400, cost=0, tpm=1_000)

    assert await lua.bucket_tokens(lua.keys.tpm) == 700


async def test_budget_counter_never_goes_negative(lua: LuaHarness) -> None:
    await lua.admit("r1", cost=5_000)
    await lua.r.set(lua.keys.budget_day, 1_000)  # e.g. rehydrated lower after Redis data loss

    await lua.settle("r1", tokens=0, cost=0)

    assert await lua.spend(lua.keys.budget_day) == 0


async def test_unlimited_tpm_skips_bucket(lua: LuaHarness) -> None:
    await lua.admit("r1", tpm=-1, tokens=100, cost=100)
    res = await lua.settle("r1", tokens=900, cost=100, tpm=-1)
    assert res.settled and res.delta_tokens == 800
    assert not await lua.r.exists(lua.keys.tpm)

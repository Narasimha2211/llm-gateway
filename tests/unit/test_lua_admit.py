from __future__ import annotations

import asyncio

import pytest
from redis.asyncio import Redis

from gateway.redis_client import ScriptRegistry

from .lua_harness import RESERVATION_TTL_S, LuaHarness


@pytest.fixture
def lua(redis: Redis, scripts: ScriptRegistry) -> LuaHarness:
    return LuaHarness(redis, scripts)


async def test_first_request_admitted_and_reservation_recorded(lua: LuaHarness) -> None:
    res = await lua.admit("r1", rpm=60, tpm=10_000, tokens=100, cost=1_000)

    assert res.allowed and res.reason == "ok"
    assert res.rpm_remaining == 59
    assert res.tpm_remaining == 9_900
    assert await lua.spend(lua.keys.budget_day) == 1_000
    assert await lua.spend(lua.keys.budget_month) == 1_000

    resv = await lua.r.hgetall(lua.keys.reservation("r1"))
    assert resv["tokens"] == "100"
    assert resv["cost_micro"] == "1000"
    assert resv["day_key"] == lua.keys.budget_day
    assert resv["month_key"] == lua.keys.budget_month
    assert 0 < await lua.r.ttl(lua.keys.reservation("r1")) <= RESERVATION_TTL_S


async def test_rpm_exhaustion_returns_retry_after(lua: LuaHarness) -> None:
    for i in range(3):
        assert (await lua.admit(f"r{i}", rpm=3)).allowed

    res = await lua.admit("r-over", rpm=3)

    assert not res.allowed and res.reason == "rpm"
    # 3 rpm refills one token per 20s; allow for test-runtime drift.
    assert 19_000 < res.retry_after_ms <= 20_000
    assert not await lua.r.exists(lua.keys.reservation("r-over"))


async def test_rpm_bucket_refills_over_time(lua: LuaHarness) -> None:
    for i in range(60):
        assert (await lua.admit(f"r{i}", rpm=60)).allowed
    assert not (await lua.admit("blocked", rpm=60)).allowed

    await lua.age(lua.keys.rpm, "ts", 1_000)  # 60 rpm = 1 token/second

    assert (await lua.admit("after-refill", rpm=60)).allowed


async def test_tpm_rejects_when_estimate_exceeds_level(lua: LuaHarness) -> None:
    assert (await lua.admit("r1", tpm=1_000, tokens=800)).allowed

    res = await lua.admit("r2", tpm=1_000, tokens=300)

    assert not res.allowed and res.reason == "tpm"
    assert res.tpm_remaining == 200
    # Needs 100 more tokens at 1000/min = 6000ms.
    assert 5_500 < res.retry_after_ms <= 6_000


async def test_oversized_request_admitted_against_full_bucket_then_creates_debt(lua: LuaHarness) -> None:
    res = await lua.admit("big", tpm=1_000, tokens=5_000)

    assert res.allowed
    assert res.tpm_remaining == 0
    assert await lua.bucket_tokens(lua.keys.tpm) == pytest.approx(-4_000, abs=5)

    nxt = await lua.admit("next", tpm=1_000, tokens=1)
    assert not nxt.allowed and nxt.reason == "tpm"
    assert nxt.retry_after_ms > 4 * 60_000  # must repay ~4000 tokens of debt first


async def test_bucket_ttl_outlives_debt(lua: LuaHarness) -> None:
    await lua.admit("big", tpm=1_000, tokens=3_000)  # -2000 → 3 min to refill to full
    assert await lua.r.pttl(lua.keys.tpm) > 3 * 60_000


async def test_rejection_is_all_or_nothing(lua: LuaHarness) -> None:
    assert (await lua.admit("r1", rpm=60, tpm=10_000, tokens=100, cost=1_000, day=1_500)).allowed
    rpm_before = await lua.bucket_tokens(lua.keys.rpm)
    tpm_before = await lua.bucket_tokens(lua.keys.tpm)

    res = await lua.admit("r2", rpm=60, tpm=10_000, tokens=100, cost=1_000, day=1_500)

    assert not res.allowed and res.reason == "budget_daily"
    assert res.retry_after_ms == 0
    # Nothing was deducted by the rejected call (levels only refill).
    assert await lua.bucket_tokens(lua.keys.rpm) == rpm_before
    assert await lua.bucket_tokens(lua.keys.tpm) == tpm_before
    assert await lua.spend(lua.keys.budget_day) == 1_000
    assert not await lua.r.exists(lua.keys.reservation("r2"))


async def test_monthly_budget_enforced_independently(lua: LuaHarness) -> None:
    assert (await lua.admit("r1", cost=1_000, month=1_500)).allowed
    res = await lua.admit("r2", cost=1_000, month=1_500)
    assert not res.allowed and res.reason == "budget_monthly"


async def test_spend_exactly_at_limit_is_allowed(lua: LuaHarness) -> None:
    assert (await lua.admit("r1", cost=1_000, day=2_000)).allowed
    assert (await lua.admit("r2", cost=1_000, day=2_000)).allowed
    assert not (await lua.admit("r3", cost=1, day=2_000)).allowed


async def test_unlimited_limits_still_track_spend(lua: LuaHarness) -> None:
    res = await lua.admit("r1", rpm=-1, tpm=-1, tokens=10**9, cost=7, day=-1, month=-1)

    assert res.allowed
    assert (res.rpm_remaining, res.tpm_remaining) == (-1, -1)
    assert await lua.spend(lua.keys.budget_day) == 7
    assert not await lua.r.exists(lua.keys.rpm)


@pytest.mark.parametrize(("kwargs", "reason"), [({"rpm": 0}, "rpm"), ({"tpm": 0}, "tpm")])
async def test_zero_limit_blocks_and_waiting_never_helps(
    lua: LuaHarness, kwargs: dict[str, int], reason: str
) -> None:
    res = await lua.admit("r1", **kwargs)
    assert not res.allowed and res.reason == reason
    assert res.retry_after_ms == -1


async def test_duplicate_request_id_does_not_double_charge(lua: LuaHarness) -> None:
    assert (await lua.admit("same", cost=1_000)).reason == "ok"

    res = await lua.admit("same", cost=1_000)

    assert res.allowed and res.reason == "duplicate"
    assert await lua.spend(lua.keys.budget_day) == 1_000
    assert await lua.bucket_tokens(lua.keys.rpm) == pytest.approx(59, abs=0.1)


async def test_budget_keys_get_ttls(lua: LuaHarness) -> None:
    await lua.admit("r1")
    assert await lua.r.ttl(lua.keys.budget_day) > 24 * 3600
    assert await lua.r.ttl(lua.keys.budget_month) > 31 * 24 * 3600


async def test_concurrent_admits_never_exceed_budget(lua: LuaHarness) -> None:
    results = await asyncio.gather(
        *(lua.admit(f"c{i}", rpm=-1, tpm=-1, cost=1_000, day=10_000) for i in range(50))
    )

    assert sum(r.allowed for r in results) == 10
    assert {r.reason for r in results if not r.allowed} == {"budget_daily"}
    assert await lua.spend(lua.keys.budget_day) == 10_000

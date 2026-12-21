from __future__ import annotations

import pytest
from redis.asyncio import Redis

from gateway.redis_client import ScriptRegistry
from gateway.redis_keys import DAY_BUDGET_TTL_S, MONTH_BUDGET_TTL_S

from .lua_harness import LuaHarness


@pytest.fixture
def lua(redis: Redis, scripts: ScriptRegistry) -> LuaHarness:
    return LuaHarness(redis, scripts)


async def sync(lua: LuaHarness, day: int, month: int) -> tuple[int, int]:
    k = lua.keys
    res = await lua.s.budget_sync(
        lua.r, [k.budget_day, k.budget_month], [day, month, DAY_BUDGET_TTL_S, MONTH_BUDGET_TTL_S]
    )
    return int(res[0]), int(res[1])


async def test_empty_redis_is_rehydrated_with_ttls(lua: LuaHarness) -> None:
    assert await sync(lua, 3_000, 50_000) == (3_000, 50_000)
    assert await lua.spend(lua.keys.budget_day) == 3_000
    assert await lua.spend(lua.keys.budget_month) == 50_000
    assert 0 < await lua.r.ttl(lua.keys.budget_day) <= DAY_BUDGET_TTL_S
    assert 0 < await lua.r.ttl(lua.keys.budget_month) <= MONTH_BUDGET_TTL_S


async def test_never_lowers_counters_holding_reservations(lua: LuaHarness) -> None:
    await lua.admit("r1", cost=9_000)  # reserved, not yet in Postgres
    assert await sync(lua, 2_000, 2_000) == (0, 0)
    assert await lua.spend(lua.keys.budget_day) == 9_000

    # Settle still reconciles correctly afterwards.
    await lua.settle("r1", tokens=10, cost=1_000)
    assert await lua.spend(lua.keys.budget_day) == 1_000


async def test_partial_loss_lifts_to_durable_total_and_is_idempotent(lua: LuaHarness) -> None:
    await lua.r.set(lua.keys.budget_day, 500)  # e.g. post-restart traffic only
    assert await sync(lua, 4_000, 4_000) == (3_500, 4_000)
    assert await sync(lua, 4_000, 4_000) == (0, 0)
    assert await lua.spend(lua.keys.budget_day) == 4_000


async def test_lifted_budget_blocks_admission(lua: LuaHarness) -> None:
    await sync(lua, 10_000, 10_000)
    res = await lua.admit("r1", cost=1, day=10_000)
    assert (res.allowed, res.reason) == (False, "budget_daily")

from __future__ import annotations

import pytest
from redis.asyncio import Redis
from redis.exceptions import ResponseError

from gateway.redis_client import ScriptRegistry

from .lua_harness import LuaHarness


@pytest.fixture
def lua(redis: Redis, scripts: ScriptRegistry) -> LuaHarness:
    return LuaHarness(redis, scripts)


async def trip(lua: LuaHarness) -> None:
    for _ in range(lua.cb.threshold):
        await lua.record("failure")
    assert await lua.cb_field("state") == "open"


async def expire_cooldown(lua: LuaHarness) -> None:
    cooldown = int(await lua.cb_field("cooldown_ms") or 0)
    await lua.age(lua.cb_key, "opened_at_ms", cooldown)


async def test_unknown_breaker_is_closed(lua: LuaHarness) -> None:
    res = await lua.acquire()
    assert res.allowed and res.state == "closed" and not res.is_probe


async def test_opens_at_threshold(lua: LuaHarness) -> None:
    for _ in range(lua.cb.threshold - 1):
        assert await lua.record("failure") == ("closed", "closed")
    assert (await lua.acquire()).allowed

    assert await lua.record("failure") == ("open", "closed")


async def test_open_breaker_short_circuits_with_retry_after(lua: LuaHarness) -> None:
    await trip(lua)

    res = await lua.acquire()

    assert not res.allowed and res.state == "open"
    assert 14_000 < res.retry_after_ms <= lua.cb.base_cooldown_ms


async def test_half_open_admits_single_probe(lua: LuaHarness) -> None:
    await trip(lua)
    await expire_cooldown(lua)

    probe = await lua.acquire()
    other = await lua.acquire()

    assert probe.allowed and probe.is_probe
    assert (probe.state, probe.prev_state) == ("half_open", "open")
    assert not other.allowed and other.state == "half_open"
    assert other.retry_after_ms > 0


async def test_probe_success_closes_and_resets_cooldown(lua: LuaHarness) -> None:
    await trip(lua)
    await expire_cooldown(lua)
    await lua.acquire()

    assert await lua.record("success") == ("closed", "half_open")
    assert await lua.cb_field("cooldown_ms") == str(lua.cb.base_cooldown_ms)
    assert (await lua.acquire()).allowed


async def test_probe_failure_reopens_with_exponential_capped_cooldown(lua: LuaHarness) -> None:
    await trip(lua)
    cooldowns = []
    for _ in range(5):
        await expire_cooldown(lua)
        assert (await lua.acquire()).is_probe
        assert await lua.record("failure") == ("open", "half_open")
        cooldowns.append(int(await lua.cb_field("cooldown_ms") or 0))

    assert cooldowns == [30_000, 60_000, 120_000, 120_000, 120_000]


async def test_success_resets_failure_streak(lua: LuaHarness) -> None:
    for outcome in ("failure", "failure", "success", "failure", "failure"):
        await lua.record(outcome)
    assert await lua.cb_field("state") in (None, "closed")


async def test_failures_outside_window_do_not_accumulate(lua: LuaHarness) -> None:
    await lua.record("failure")
    await lua.record("failure")
    await lua.age(lua.cb_key, "window_start_ms", lua.cb.window_ms + 1)

    assert await lua.record("failure") == ("closed", "closed")  # window restarted: count = 1
    assert await lua.cb_field("failures") == "1"


async def test_leaked_probe_lease_is_reclaimed(lua: LuaHarness) -> None:
    await trip(lua)
    await expire_cooldown(lua)
    assert (await lua.acquire()).is_probe  # this probe's gateway "crashes" and never records
    assert not (await lua.acquire()).allowed

    await lua.age(lua.cb_key, "probe_started_ms", lua.cb.probe_timeout_ms)

    assert (await lua.acquire()).is_probe


async def test_results_while_open_are_ignored(lua: LuaHarness) -> None:
    await trip(lua)
    assert await lua.record("success") == ("open", "open")
    assert await lua.cb_field("state") == "open"


async def test_invalid_outcome_is_rejected(lua: LuaHarness) -> None:
    with pytest.raises(ResponseError, match="outcome must be"):
        await lua.record("meh")

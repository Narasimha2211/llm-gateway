"""Behaviour when Redis is unreachable: admission follows FailMode; breakers degrade to local state."""

from __future__ import annotations

import uuid
from decimal import Decimal

import pytest
from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.limits.admission import AdmissionController, AdmissionUnavailableError
from gateway.limits.estimator import Estimate
from gateway.redis_client import ScriptRegistry, create_redis
from gateway.routing.circuit_breaker import BreakerConfig, CircuitBreaker, LocalBreaker
from gateway.schemas.internal import TeamContext
from gateway.settings import FailMode, Settings

TEAM = TeamContext(uuid.uuid4(), "t", uuid.uuid4(), 60, 1000, Decimal("1"), None, None)
EST = Estimate(10, 11, 100, None, 50)


@pytest.fixture
async def dead_redis() -> Redis:
    # Production client factory pointed at a port nothing listens on: every command fails fast.
    return create_redis(Settings(_env_file=None, redis_url="redis://127.0.0.1:1/0"))  # type: ignore[call-arg]


async def test_dead_redis_fails_fast(dead_redis: Redis) -> None:
    import time

    started = time.monotonic()
    with pytest.raises(RedisError):
        await dead_redis.ping()
    assert time.monotonic() - started < 1.0


async def test_admission_fail_closed_rejects(dead_redis: Redis) -> None:
    ctl = AdmissionController(
        dead_redis, ScriptRegistry.from_package(), fail_mode=FailMode.CLOSED, reservation_ttl_s=60
    )
    with pytest.raises(AdmissionUnavailableError):
        await ctl.admit(TEAM, "r1", EST)


async def test_admission_fail_open_admits_untracked_and_settle_is_noop(dead_redis: Redis) -> None:
    ctl = AdmissionController(
        dead_redis, ScriptRegistry.from_package(), fail_mode=FailMode.OPEN, reservation_ttl_s=60
    )
    resv = await ctl.admit(TEAM, "r1", EST)
    assert not resv.tracked
    assert await ctl.settle(resv, actual_tokens=5, actual_cost_micro=5) is False  # never raises


async def test_breaker_degrades_to_local_state(dead_redis: Redis) -> None:
    transitions: list[tuple[str, str, str]] = []
    cb = CircuitBreaker(
        dead_redis,
        ScriptRegistry.from_package(),
        BreakerConfig(failure_threshold=2),
        on_transition=lambda *t: transitions.append(t),
    )
    assert (await cb.acquire("openai")).allowed
    await cb.record("openai", success=False)
    assert await cb.record("openai", success=False) == "open"
    assert not (await cb.acquire("openai")).allowed
    assert await cb.state("openai") == "open"
    assert ("openai", "closed", "open") in transitions


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_local_breaker_full_cycle_matches_lua_semantics() -> None:
    clock = Clock()
    lb = LocalBreaker(BreakerConfig(failure_threshold=2, base_cooldown_ms=1000, max_cooldown_ms=3000), clock)
    lb.record("p", False)
    assert lb.record("p", False) == ("open", "closed")
    assert not lb.acquire("p")[0].allowed

    clock.t += 1.0  # cooldown elapsed
    probe, prev = lb.acquire("p")
    assert probe.is_probe and prev == "open"
    assert not lb.acquire("p")[0].allowed  # single probe
    assert lb.record("p", False) == ("open", "half_open")  # re-open, cooldown doubles to 2000ms

    clock.t += 1.5
    assert not lb.acquire("p")[0].allowed
    clock.t += 0.5
    assert lb.acquire("p")[0].is_probe
    assert lb.record("p", True) == ("closed", "half_open")
    assert lb.acquire("p")[0].allowed

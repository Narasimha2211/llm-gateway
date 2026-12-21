"""Typed test wrappers around the raw Lua scripts, plus helpers to simulate elapsed time.

The scripts read the Redis server clock, so tests "age" state by moving stored timestamps into the past
instead of sleeping or adding a test-only clock override to production code.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from redis.asyncio import Redis

from gateway.redis_client import ScriptRegistry
from gateway.redis_keys import DAY_BUDGET_TTL_S, MONTH_BUDGET_TTL_S, TeamKeys, breaker_key, team_keys

RESERVATION_TTL_S = 600


@dataclass(frozen=True)
class AdmitResult:
    allowed: bool
    reason: str
    retry_after_ms: int
    rpm_remaining: int
    tpm_remaining: int


@dataclass(frozen=True)
class SettleResult:
    settled: bool
    delta_tokens: int
    delta_cost_micro: int


@dataclass(frozen=True)
class AcquireResult:
    allowed: bool
    state: str
    retry_after_ms: int
    is_probe: bool
    prev_state: str


@dataclass(frozen=True)
class CBConfig:
    threshold: int = 3
    window_ms: int = 30_000
    base_cooldown_ms: int = 15_000
    max_cooldown_ms: int = 120_000
    max_probes: int = 1
    probe_timeout_ms: int = 30_000


class LuaHarness:
    def __init__(self, r: Redis, scripts: ScriptRegistry) -> None:
        self.r = r
        self.s = scripts
        self.keys: TeamKeys = team_keys(uuid.uuid4())
        self.cb_key = breaker_key("openai")
        self.cb = CBConfig()

    # ---- admission -------------------------------------------------------------------------------
    async def admit(
        self,
        request_id: str,
        *,
        rpm: int = 60,
        tpm: int = 100_000,
        tokens: int = 100,
        cost: int = 1_000,
        day: int = -1,
        month: int = -1,
    ) -> AdmitResult:
        k = self.keys
        res = await self.s.admit(
            self.r,
            [k.rpm, k.tpm, k.budget_day, k.budget_month, k.reservation(request_id)],
            [rpm, tpm, tokens, cost, day, month, RESERVATION_TTL_S, DAY_BUDGET_TTL_S, MONTH_BUDGET_TTL_S],
        )
        return AdmitResult(bool(res[0]), str(res[1]), int(res[2]), int(res[3]), int(res[4]))

    async def settle(self, request_id: str, *, tokens: int, cost: int, tpm: int = 100_000) -> SettleResult:
        k = self.keys
        res = await self.s.settle(
            self.r,
            [k.tpm, k.budget_day, k.budget_month, k.reservation(request_id)],
            [tokens, cost, tpm, DAY_BUDGET_TTL_S, MONTH_BUDGET_TTL_S],
        )
        return SettleResult(bool(res[0]), int(res[1]), int(res[2]))

    async def bucket_tokens(self, key: str) -> float:
        raw = await self.r.hget(key, "tokens")
        assert raw is not None, f"bucket {key} missing"
        return float(raw)

    async def spend(self, key: str) -> int:
        raw = await self.r.get(key)
        return int(raw) if raw is not None else 0

    # ---- circuit breaker -------------------------------------------------------------------------
    async def acquire(self) -> AcquireResult:
        res = await self.s.cb_acquire(self.r, [self.cb_key], [self.cb.max_probes, self.cb.probe_timeout_ms])
        return AcquireResult(bool(res[0]), str(res[1]), int(res[2]), bool(res[3]), str(res[4]))

    async def record(self, outcome: str) -> tuple[str, str]:
        c = self.cb
        res = await self.s.cb_record(
            self.r,
            [self.cb_key],
            [outcome, c.threshold, c.window_ms, c.base_cooldown_ms, c.max_cooldown_ms],
        )
        return str(res[0]), str(res[1])

    async def cb_field(self, field: str) -> str | None:
        value = await self.r.hget(self.cb_key, field)
        return None if value is None else str(value)

    # ---- time travel -----------------------------------------------------------------------------
    async def age(self, key: str, field: str, ms: int) -> None:
        """Move a stored millisecond timestamp ``ms`` into the past."""
        raw = await self.r.hget(key, field)
        assert raw is not None, f"{key}.{field} missing"
        await self.r.hset(key, field, int(float(raw)) - ms)

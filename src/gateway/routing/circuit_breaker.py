"""Per-provider circuit breaker, shared by every gateway replica via Redis (cb_acquire / cb_record).

If Redis is unreachable, each replica degrades to an in-process breaker with the same rules, so a dead
provider still gets bypassed (per replica) rather than every request paying its timeout.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.redis_client import ScriptRegistry
from gateway.redis_keys import breaker_key
from gateway.settings import Settings

log = logging.getLogger(__name__)

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"
TransitionHook = Callable[[str, str, str], None]  # (provider, from_state, to_state)


@dataclass(frozen=True, slots=True)
class BreakerConfig:
    failure_threshold: int = 5
    window_ms: int = 30_000
    base_cooldown_ms: int = 15_000
    max_cooldown_ms: int = 120_000
    max_probes: int = 1
    probe_timeout_ms: int = 30_000

    @classmethod
    def from_settings(cls, s: Settings) -> BreakerConfig:
        return cls(
            s.cb_failure_threshold,
            s.cb_window_ms,
            s.cb_base_cooldown_ms,
            s.cb_max_cooldown_ms,
            s.cb_half_open_max_probes,
            s.cb_probe_timeout_ms,
        )


@dataclass(frozen=True, slots=True)
class Permit:
    allowed: bool
    state: str
    retry_after_ms: int = 0
    is_probe: bool = False


@dataclass(slots=True)
class _LocalState:
    state: str = CLOSED
    failures: int = 0
    window_start: float = 0.0
    opened_at: float = 0.0
    cooldown_ms: int = 0
    probes: int = 0
    probe_started: float = 0.0


@dataclass
class LocalBreaker:
    """In-process mirror of the Lua scripts' state machine (Redis-outage fallback)."""

    config: BreakerConfig
    clock: Callable[[], float] = time.monotonic
    _states: dict[str, _LocalState] = field(default_factory=dict)

    def _now_ms(self) -> float:
        return self.clock() * 1000

    def acquire(self, provider: str) -> tuple[Permit, str]:
        st = self._states.setdefault(provider, _LocalState())
        prev = st.state
        if st.state == CLOSED:
            return Permit(True, CLOSED), prev
        now = self._now_ms()
        if st.state == OPEN:
            reopen = st.opened_at + st.cooldown_ms
            if now < reopen:
                return Permit(False, OPEN, int(reopen - now)), prev
            st.state, st.probes = HALF_OPEN, 0
        if st.probes >= self.config.max_probes and now - st.probe_started >= self.config.probe_timeout_ms:
            st.probes = 0
        if st.probes < self.config.max_probes:
            st.probes += 1
            st.probe_started = now
            return Permit(True, HALF_OPEN, is_probe=True), prev
        return Permit(
            False, HALF_OPEN, int(max(1, st.probe_started + self.config.probe_timeout_ms - now))
        ), prev

    def record(self, provider: str, success: bool) -> tuple[str, str]:
        c = self.config
        st = self._states.setdefault(provider, _LocalState())
        prev = st.state
        if st.state == OPEN:
            return OPEN, prev
        now = self._now_ms()
        if success:
            if st.state == HALF_OPEN:
                st.state, st.cooldown_ms, st.probes = CLOSED, c.base_cooldown_ms, 0
            st.failures = 0
            return st.state, prev
        if st.state == HALF_OPEN:
            st.cooldown_ms = min(max(st.cooldown_ms, c.base_cooldown_ms) * 2, c.max_cooldown_ms)
            st.state, st.opened_at, st.probes = OPEN, now, 0
            return OPEN, prev
        if st.failures == 0 or now - st.window_start > c.window_ms:
            st.failures, st.window_start = 1, now
        else:
            st.failures += 1
        if st.failures >= c.failure_threshold:
            st.state, st.opened_at, st.cooldown_ms, st.failures, st.probes = (
                OPEN,
                now,
                c.base_cooldown_ms,
                0,
                0,
            )
        return st.state, prev


class CircuitBreaker:
    def __init__(
        self,
        redis: Redis,
        scripts: ScriptRegistry,
        config: BreakerConfig,
        *,
        on_transition: TransitionHook | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._redis = redis
        self._scripts = scripts
        self.config = config
        self._on_transition = on_transition
        self._local = LocalBreaker(config, clock)

    def _transition(self, provider: str, prev: str, new: str) -> None:
        if prev != new:
            log.warning("circuit %s: %s -> %s", provider, prev, new)
            if self._on_transition is not None:
                self._on_transition(provider, prev, new)

    async def acquire(self, provider: str) -> Permit:
        try:
            res = await self._scripts.cb_acquire(
                self._redis, [breaker_key(provider)], [self.config.max_probes, self.config.probe_timeout_ms]
            )
        except RedisError as exc:
            log.error("breaker redis unavailable, using local state for %s: %s", provider, exc)
            permit, prev = self._local.acquire(provider)
            self._transition(provider, prev, permit.state)
            return permit
        permit = Permit(bool(int(res[0])), str(res[1]), int(res[2]), bool(int(res[3])))
        self._transition(provider, str(res[4]), permit.state)
        return permit

    async def record(self, provider: str, *, success: bool) -> str:
        c = self.config
        try:
            res = await self._scripts.cb_record(
                self._redis,
                [breaker_key(provider)],
                [
                    "success" if success else "failure",
                    c.failure_threshold,
                    c.window_ms,
                    c.base_cooldown_ms,
                    c.max_cooldown_ms,
                ],
            )
            new, prev = str(res[0]), str(res[1])
        except RedisError as exc:
            log.error("breaker redis unavailable, using local state for %s: %s", provider, exc)
            new, prev = self._local.record(provider, success)
        self._transition(provider, prev, new)
        return new

    async def state(self, provider: str) -> str:
        try:
            value = await self._redis.hget(breaker_key(provider), "state")
        except RedisError:
            st = self._local._states.get(provider)
            return st.state if st else CLOSED
        return str(value) if value else CLOSED

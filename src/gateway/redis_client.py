"""Redis connection pool and Lua script execution.

Scripts are invoked with ``EVALSHA``. The SHA1 is computed locally from the source, so no round trip is
needed to learn it. If Redis answers ``NOSCRIPT`` (restart, failover to a fresh replica, ``SCRIPT FLUSH``),
the script is reloaded with ``SCRIPT LOAD`` and the call is retried exactly once.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Sequence
from importlib import resources
from typing import Any

from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import ExponentialWithJitterBackoff
from redis.exceptions import NoScriptError

from gateway.settings import Settings

log = logging.getLogger(__name__)

ScriptArg = str | int
ReloadHook = Callable[[str], None]

SCRIPT_NAMES = ("admit", "settle", "cb_acquire", "cb_record", "budget_sync")


def create_redis(settings: Settings) -> Redis:
    # redis-py's default policy retries 10x with backoff (~4s per command against a dead server). On the
    # request path that turns a Redis outage into multi-second stalls on every request, so fail fast and
    # let FailMode decide.
    return Redis.from_url(
        settings.redis_url,
        decode_responses=True,
        max_connections=settings.redis_max_connections,
        health_check_interval=30,
        socket_connect_timeout=1,
        socket_timeout=1,
        retry=Retry(ExponentialWithJitterBackoff(base=0.01, cap=0.1), retries=1),
    )


class LuaScript:
    """One Lua script, executed by SHA with transparent ``NOSCRIPT`` recovery."""

    __slots__ = ("_on_reload", "name", "sha", "source")

    def __init__(self, name: str, source: str, on_reload: ReloadHook | None = None) -> None:
        self.name = name
        self.source = source
        self.sha = hashlib.sha1(source.encode(), usedforsecurity=False).hexdigest()
        self._on_reload = on_reload

    async def load(self, client: Redis) -> None:
        loaded = await client.script_load(self.source)
        if loaded != self.sha:  # would mean the source was altered in transit / encoding mismatch
            raise RuntimeError(f"SHA mismatch for {self.name}: local {self.sha}, redis {loaded}")

    async def __call__(self, client: Redis, keys: Sequence[str], args: Sequence[ScriptArg] = ()) -> Any:
        try:
            return await client.evalsha(self.sha, len(keys), *keys, *args)
        except NoScriptError:
            log.warning("redis script cache miss; reloading", extra={"script": self.name})
            if self._on_reload is not None:
                self._on_reload(self.name)
            await self.load(client)
            return await client.evalsha(self.sha, len(keys), *keys, *args)


class ScriptRegistry:
    """All gateway Lua scripts, loaded from the ``gateway.limits/lua`` package directory."""

    def __init__(self, scripts: dict[str, LuaScript]) -> None:
        missing = set(SCRIPT_NAMES) - scripts.keys()
        if missing:
            raise ValueError(f"missing scripts: {sorted(missing)}")
        self._scripts = scripts

    @classmethod
    def from_package(cls, on_reload: ReloadHook | None = None) -> ScriptRegistry:
        lua_dir = resources.files("gateway.limits").joinpath("lua")
        scripts = {
            name: LuaScript(name, lua_dir.joinpath(f"{name}.lua").read_text(encoding="utf-8"), on_reload)
            for name in SCRIPT_NAMES
        }
        return cls(scripts)

    async def load_all(self, client: Redis) -> None:
        """Warm the script cache at startup (optional; ``NOSCRIPT`` recovery covers a cold cache)."""
        for script in self._scripts.values():
            await script.load(client)

    def __getitem__(self, name: str) -> LuaScript:
        return self._scripts[name]

    @property
    def admit(self) -> LuaScript:
        return self._scripts["admit"]

    @property
    def settle(self) -> LuaScript:
        return self._scripts["settle"]

    @property
    def cb_acquire(self) -> LuaScript:
        return self._scripts["cb_acquire"]

    @property
    def cb_record(self) -> LuaScript:
        return self._scripts["cb_record"]

    @property
    def budget_sync(self) -> LuaScript:
        return self._scripts["budget_sync"]

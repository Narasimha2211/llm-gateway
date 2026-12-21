from __future__ import annotations

import hashlib

import pytest
from redis.asyncio import Redis
from redis.exceptions import ResponseError

from gateway.redis_client import SCRIPT_NAMES, LuaScript, ScriptRegistry
from gateway.redis_keys import breaker_key


def test_registry_loads_every_script_from_package() -> None:
    reg = ScriptRegistry.from_package()
    for name in SCRIPT_NAMES:
        script = reg[name]
        assert script.source.strip()
        assert script.sha == hashlib.sha1(script.source.encode()).hexdigest()  # noqa: S324


def test_registry_rejects_missing_scripts() -> None:
    with pytest.raises(ValueError, match="missing scripts"):
        ScriptRegistry({"admit": LuaScript("admit", "return 1")})


async def test_local_sha_matches_redis(redis: Redis) -> None:
    reg = ScriptRegistry.from_package()
    await reg.load_all(redis)  # raises on mismatch
    assert all(await redis.script_exists(*(reg[n].sha for n in SCRIPT_NAMES)))


async def test_noscript_triggers_transparent_reload(redis: Redis) -> None:
    reloads: list[str] = []
    reg = ScriptRegistry.from_package(on_reload=reloads.append)
    args = [1, 30_000]
    await redis.script_flush()  # script cache is server-wide; FLUSHDB does not clear it

    # Cold cache: EVALSHA → NOSCRIPT → SCRIPT LOAD → EVALSHA.
    first = await reg.cb_acquire(redis, [breaker_key("openai")], args)
    assert first[0] == 1
    assert reloads == ["cb_acquire"]

    await reg.cb_acquire(redis, [breaker_key("openai")], args)
    assert reloads == ["cb_acquire"]  # warm: no reload

    await redis.script_flush()  # simulates Redis restart / failover
    await reg.cb_acquire(redis, [breaker_key("openai")], args)
    assert reloads == ["cb_acquire", "cb_acquire"]


async def test_script_errors_propagate_without_reload(redis: Redis) -> None:
    reloads: list[str] = []
    reg = ScriptRegistry.from_package(on_reload=reloads.append)
    await reg.load_all(redis)

    with pytest.raises(ResponseError):
        await reg.cb_record(redis, [breaker_key("openai")], ["bogus", 3, 1, 1, 1])
    assert reloads == []

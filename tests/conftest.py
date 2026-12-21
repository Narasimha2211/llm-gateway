"""Shared fixtures.

``redis`` is parametrized:
  * ``fake``: fakeredis running the real Lua scripts through lupa. Pure unit, no Docker.
  * ``real``: a real Redis 7 server, marked ``integration`` + ``lua``. It uses ``TEST_REDIS_URL`` when set
    (that DB is FLUSHED, so point it at a throwaway instance); otherwise it starts a testcontainer.
    It is skipped with a reason when neither is available.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator

import fakeredis
import pytest
from redis.asyncio import Redis

from gateway.redis_client import ScriptRegistry

REDIS_IMAGE = "redis:7.4-alpine"


@pytest.fixture(scope="session")
def real_redis_url() -> Iterator[str]:
    url = os.environ.get("TEST_REDIS_URL")
    if url:
        yield url
        return
    try:
        from testcontainers.community.redis import RedisContainer
    except ImportError:  # pragma: no cover - older testcontainers layout
        try:
            from testcontainers.redis import RedisContainer
        except ImportError:
            pytest.skip("testcontainers not installed and TEST_REDIS_URL not set")
    try:  # the constructor already talks to the Docker daemon
        container = RedisContainer(REDIS_IMAGE)
        container.start()
    except Exception as exc:  # Docker not running / not installed
        pytest.skip(f"real Redis unavailable (set TEST_REDIS_URL or start Docker): {exc}")
    try:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(6379)
        yield f"redis://{host}:{port}/0"
    finally:
        container.stop()


@pytest.fixture(
    params=[
        "fake",
        pytest.param("real", marks=[pytest.mark.integration, pytest.mark.lua]),
    ]
)
async def redis(request: pytest.FixtureRequest) -> AsyncIterator[Redis]:
    if request.param == "fake":
        client: Redis = fakeredis.FakeAsyncRedis(server=fakeredis.FakeServer(), decode_responses=True)
    else:
        client = Redis.from_url(request.getfixturevalue("real_redis_url"), decode_responses=True)
        await client.flushdb()
    try:
        yield client
    finally:
        await client.flushdb()
        await client.aclose()


@pytest.fixture(scope="session")
def scripts() -> ScriptRegistry:
    return ScriptRegistry.from_package()

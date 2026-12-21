"""Virtual API keys: generation, hashing and cached lookup.

Raw keys are shown once at creation and never stored. Only SHA-256 digests are persisted, and the
Redis auth cache is keyed by the hex digest. Unknown keys are negatively cached briefly, so a flood of bad
keys can't hammer Postgres.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
from datetime import UTC, datetime
from typing import Protocol

from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.redis_keys import auth_cache_key
from gateway.schemas.internal import TeamContext

log = logging.getLogger(__name__)

KEY_PREFIX = "sk-gw-"
DISPLAY_PREFIX_LEN = len(KEY_PREFIX) + 4
AUTH_CACHE_TTL_S = 60
NEGATIVE_CACHE_TTL_S = 10
_INVALID = "__invalid__"


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(raw: str) -> bytes:
    return hashlib.sha256(raw.encode()).digest()


class KeyLookup(Protocol):
    async def lookup(self, key_hash: bytes) -> tuple[TeamContext, datetime | None] | None: ...


class MemoryKeyStore:
    """Raw key → TeamContext. For tests and local demos."""

    def __init__(self, keys: dict[str, TeamContext] | None = None) -> None:
        self._by_hash = {hash_key(k): v for k, v in (keys or {}).items()}

    def add(self, raw: str, ctx: TeamContext) -> None:
        self._by_hash[hash_key(raw)] = ctx

    async def lookup(self, key_hash: bytes) -> tuple[TeamContext, datetime | None] | None:
        ctx = self._by_hash.get(key_hash)
        return None if ctx is None else (ctx, None)


class CachedKeyStore:
    def __init__(self, redis: Redis, inner: KeyLookup) -> None:
        self._redis = redis
        self._inner = inner

    async def resolve(self, raw_key: str) -> TeamContext | None:
        if not raw_key.startswith(KEY_PREFIX):
            return None
        digest = hash_key(raw_key)
        cache_key = auth_cache_key(digest.hex())
        try:
            cached = await self._redis.get(cache_key)
        except RedisError as exc:
            log.warning("auth cache unavailable: %s", exc)
            cached = None
        if cached == _INVALID:
            return None
        if cached:
            return TeamContext.from_json(cached if isinstance(cached, str) else cached.decode())

        found = await self._inner.lookup(digest)
        try:
            if found is None:
                await self._redis.set(cache_key, _INVALID, ex=NEGATIVE_CACHE_TTL_S)
                return None
            ctx, expires_at = found
            ttl = AUTH_CACHE_TTL_S
            if expires_at is not None:  # never cache past the key's own expiry
                ttl = min(ttl, int((expires_at - datetime.now(UTC)).total_seconds()))
            if ttl > 0:
                await self._redis.set(cache_key, ctx.to_json(), ex=ttl)
        except RedisError as exc:
            log.warning("auth cache write failed: %s", exc)
        return None if found is None else found[0]

    async def invalidate(self, key_hashes: list[bytes]) -> None:
        if key_hashes:
            await self._redis.delete(*(auth_cache_key(h.hex()) for h in key_hashes))

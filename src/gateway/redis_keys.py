"""The single source of truth for Redis key names.

Every key a Lua script touches for one team carries the ``{team_id}`` hash tag, so in Redis Cluster they all
hash to the same slot and a script can touch them atomically. Never hand-format these strings elsewhere.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

PREFIX = "gw"

# Budget counters outlive their period slightly so a request admitted at 23:59:59 can still settle.
DAY_BUDGET_TTL_S = 48 * 3600
MONTH_BUDGET_TTL_S = 35 * 24 * 3600

PRICING_VERSION_KEY = f"{PREFIX}:pricing:version"


def _tag(value: uuid.UUID | str) -> str:
    raw = str(value)
    if not raw or "{" in raw or "}" in raw:
        raise ValueError(f"invalid hash-tag value: {raw!r}")
    return "{" + raw + "}"


@dataclass(frozen=True, slots=True)
class TeamKeys:
    """Keys for one team at one instant (budget keys are bucketed by UTC day/month)."""

    team_id: str
    rpm: str
    tpm: str
    budget_day: str
    budget_month: str

    def reservation(self, request_id: str) -> str:
        if not request_id:
            raise ValueError("request_id must be non-empty")
        return f"{PREFIX}:resv:{_tag(self.team_id)}:{request_id}"


def team_keys(team_id: uuid.UUID | str, now: datetime | None = None) -> TeamKeys:
    """Build the key set for ``team_id`` at ``now`` (timezone-aware; defaults to current UTC time)."""
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    now = now.astimezone(UTC)
    tag = _tag(team_id)
    return TeamKeys(
        team_id=str(team_id),
        rpm=f"{PREFIX}:rl:{tag}:rpm",
        tpm=f"{PREFIX}:rl:{tag}:tpm",
        budget_day=f"{PREFIX}:bud:{tag}:d:{now:%Y%m%d}",
        budget_month=f"{PREFIX}:bud:{tag}:m:{now:%Y%m}",
    )


def auth_cache_key(key_hash_hex: str) -> str:
    return f"{PREFIX}:auth:{key_hash_hex}"


def breaker_key(provider: str) -> str:
    return f"{PREFIX}:cb:{_tag(provider)}"

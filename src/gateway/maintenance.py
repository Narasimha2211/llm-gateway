"""Background upkeep: pricing refresh and Redis budget rehydration from Postgres.

Both jobs are safe to run on every replica at once. A pricing refresh only swaps this process's
in-memory table, and ``budget_sync.lua`` only ever raises a counter to the durable total.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.accounting.pricing import PricingTable, usd_to_micro
from gateway.db.models import TeamSpendDaily
from gateway.redis_client import ScriptRegistry
from gateway.redis_keys import DAY_BUDGET_TTL_S, MONTH_BUDGET_TTL_S, team_keys
from gateway.routing.config import RoutingConfig

log = logging.getLogger(__name__)

PricingLoader = Callable[[], Awaitable[PricingTable]]


async def refresh_pricing(live: PricingTable, load: PricingLoader, routing: RoutingConfig) -> bool:
    """Swap in freshly loaded prices. The live table is kept if loading fails, returns nothing, or
    leaves a routing target unpriced: a bad pricing edit must never make requests unbillable."""
    try:
        fresh = await load()
    except (SQLAlchemyError, OSError) as exc:
        log.warning("pricing refresh failed; keeping current prices: %s", exc)
        return False
    if not len(fresh):
        return False
    if missing := fresh.missing(routing.targets()):
        log.error(
            "pricing refresh rejected; unpriced targets %s",
            [f"{t.provider}/{t.model}" for t in missing],
        )
        return False
    changed = live.replace_with(fresh)
    if changed:
        log.info("pricing table updated", extra={"models": len(fresh)})
    return changed


@dataclass(frozen=True)
class SyncResult:
    teams: int
    raised_day_micro: int
    raised_month_micro: int


async def sync_budgets(
    redis: Redis,
    scripts: ScriptRegistry,
    sessions: async_sessionmaker[AsyncSession],
    now: datetime | None = None,
) -> SyncResult:
    """Lift every team's Redis day/month spend counters to Postgres ``team_spend_daily`` totals."""
    now = (now or datetime.now(UTC)).astimezone(UTC)
    today = now.date()
    t = TeamSpendDaily
    stmt = (
        select(
            t.team_id,
            func.coalesce(func.sum(t.cost_usd).filter(t.day == today), 0),
            func.sum(t.cost_usd),
        )
        .where(t.day >= today.replace(day=1), t.day <= today)
        .group_by(t.team_id)
    )
    async with sessions() as session:
        rows = (await session.execute(stmt)).all()

    raised_day = raised_month = 0
    for team_id, day_usd, month_usd in rows:
        keys = team_keys(team_id, now)
        res = await scripts.budget_sync(
            redis,
            [keys.budget_day, keys.budget_month],
            [usd_to_micro(day_usd), usd_to_micro(month_usd), DAY_BUDGET_TTL_S, MONTH_BUDGET_TTL_S],
        )
        raised_day += int(res[0])
        raised_month += int(res[1])
    if raised_day or raised_month:
        log.warning(
            "redis budget counters were behind postgres; rehydrated",
            extra={"teams": len(rows), "raised_day_micro": raised_day, "raised_month_micro": raised_month},
        )
    return SyncResult(len(rows), raised_day, raised_month)


class Maintenance:
    """Runs ``jobs`` (name → (interval_s, coroutine factory)) forever; one failure never stops a loop."""

    def __init__(self, jobs: dict[str, tuple[float, Callable[[], Awaitable[object]]]]) -> None:
        self._jobs = jobs
        self._tasks: list[asyncio.Task[None]] = []

    def start(self) -> None:
        for name, (interval, job) in self._jobs.items():
            self._tasks.append(asyncio.create_task(self._loop(name, interval, job), name=f"maint-{name}"))

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()

    @staticmethod
    async def _loop(name: str, interval: float, job: Callable[[], Awaitable[object]]) -> None:
        while True:
            await asyncio.sleep(interval)
            try:
                await job()
            except (RedisError, SQLAlchemyError, OSError) as exc:
                log.warning("maintenance job %s failed: %s", name, exc)
            except Exception:
                log.exception("maintenance job %s crashed", name)

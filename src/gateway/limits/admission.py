"""Admission (admit.lua) and settlement (settle.lua) for one request.

Redis outages follow ``FailMode``: ``closed`` rejects with 503, so no budget can be overspent;
``open`` admits without tracking. Settlement never raises: by then the response has been produced,
and a lost settle is bounded by the reservation TTL plus the Postgres rollup (rehydration, Phase 5).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.accounting.pricing import usd_to_micro
from gateway.limits.estimator import Estimate
from gateway.redis_client import ScriptRegistry
from gateway.redis_keys import DAY_BUDGET_TTL_S, MONTH_BUDGET_TTL_S, TeamKeys, team_keys
from gateway.schemas.internal import TeamContext
from gateway.settings import FailMode

log = logging.getLogger(__name__)

UNLIMITED = -1


class AdmissionDeniedError(Exception):
    """reason: rpm | tpm | budget_daily | budget_monthly"""

    def __init__(self, reason: str, retry_after_ms: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry_after_ms = retry_after_ms

    @property
    def is_budget(self) -> bool:
        return self.reason.startswith("budget")


class AdmissionUnavailableError(Exception):
    """Redis unreachable and fail mode is closed."""


@dataclass(frozen=True, slots=True)
class Reservation:
    request_id: str
    keys: TeamKeys | None  # None: admitted without tracking (fail-open)
    tokens: int
    cost_micro: int
    tpm_limit: int
    rpm_remaining: int = UNLIMITED
    tpm_remaining: int = UNLIMITED

    @property
    def tracked(self) -> bool:
        return self.keys is not None


def _limit_micro(usd: Decimal | None) -> int:
    return UNLIMITED if usd is None else usd_to_micro(usd)


class AdmissionController:
    def __init__(
        self, redis: Redis, scripts: ScriptRegistry, *, fail_mode: FailMode, reservation_ttl_s: int
    ) -> None:
        self._redis = redis
        self._scripts = scripts
        self._fail_mode = fail_mode
        self._resv_ttl = reservation_ttl_s

    async def admit(
        self, team: TeamContext, request_id: str, est: Estimate, *, now: datetime | None = None
    ) -> Reservation:
        keys = team_keys(team.team_id, now)
        try:
            res = await self._scripts.admit(
                self._redis,
                [keys.rpm, keys.tpm, keys.budget_day, keys.budget_month, keys.reservation(request_id)],
                [
                    team.rpm_limit,
                    team.tpm_limit,
                    est.total_tokens,
                    est.cost_micro,
                    _limit_micro(team.daily_budget_usd),
                    _limit_micro(team.monthly_budget_usd),
                    self._resv_ttl,
                    DAY_BUDGET_TTL_S,
                    MONTH_BUDGET_TTL_S,
                ],
            )
        except RedisError as exc:
            if self._fail_mode is FailMode.OPEN:
                log.error("redis unavailable; admitting untracked (fail-open): %s", exc)
                return Reservation(request_id, None, est.total_tokens, est.cost_micro, team.tpm_limit)
            raise AdmissionUnavailableError(str(exc)) from exc

        allowed, reason, retry_after_ms = int(res[0]), str(res[1]), int(res[2])
        if not allowed:
            raise AdmissionDeniedError(reason, retry_after_ms)
        return Reservation(
            request_id,
            keys,
            est.total_tokens,
            est.cost_micro,
            team.tpm_limit,
            rpm_remaining=int(res[3]),
            tpm_remaining=int(res[4]),
        )

    async def settle(self, resv: Reservation, *, actual_tokens: int, actual_cost_micro: int) -> bool:
        if resv.keys is None:
            return False
        k = resv.keys
        try:
            res = await self._scripts.settle(
                self._redis,
                [k.tpm, k.budget_day, k.budget_month, k.reservation(resv.request_id)],
                [
                    max(0, actual_tokens),
                    max(0, actual_cost_micro),
                    resv.tpm_limit,
                    DAY_BUDGET_TTL_S,
                    MONTH_BUDGET_TTL_S,
                ],
            )
        except RedisError as exc:
            log.error("settle failed for %s (reservation expires on its own): %s", resv.request_id, exc)
            return False
        return bool(int(res[0]))

    async def spend_micro(self, team_id: object, *, now: datetime | None = None) -> tuple[int, int]:
        keys = team_keys(str(team_id), now)
        day, month = await self._redis.mget([keys.budget_day, keys.budget_month])
        return int(day or 0), int(month or 0)

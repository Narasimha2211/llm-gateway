"""Liveness (process up), readiness (dependencies reachable) and Prometheus ``/metrics``."""

from __future__ import annotations

import asyncio
import hmac
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST
from redis.exceptions import RedisError
from sqlalchemy import text

from gateway.api.deps import AppState, bearer_token, get_state
from gateway.api.errors import GatewayError
from gateway.observability.metrics import STATE_VALUE

router = APIRouter()

CHECK_TIMEOUT_S = 2.0


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(state: AppState = Depends(get_state)) -> JSONResponse:
    checks: dict[str, str] = {}
    try:
        async with asyncio.timeout(CHECK_TIMEOUT_S):
            await state.redis.ping()
        checks["redis"] = "ok"
    except Exception as exc:
        checks["redis"] = f"error: {type(exc).__name__}"

    if state.session_factory is not None:
        try:
            async with asyncio.timeout(CHECK_TIMEOUT_S), state.session_factory() as session:
                await session.execute(text("SELECT 1"))
            checks["postgres"] = "ok"
        except Exception as exc:
            checks["postgres"] = f"error: {type(exc).__name__}"

    # Informational only: an open breaker means degraded routing, not an unready gateway.
    providers: dict[str, Any] = {}
    for name in state.provider_names:
        providers[name] = await state.breaker.state(name)

    ready = all(v == "ok" for v in checks.values())
    return JSONResponse(
        {"status": "ready" if ready else "not_ready", "checks": checks, "circuit_breakers": providers},
        status_code=200 if ready else 503,
    )


@router.get("/metrics", include_in_schema=False)
async def metrics(request: Request, state: AppState = Depends(get_state)) -> Response:
    required = state.settings.metrics_token.get_secret_value()
    if required:
        token = bearer_token(request) or ""
        if not hmac.compare_digest(token.encode(), required.encode()):
            raise GatewayError(401, "invalid metrics token", code="invalid_api_key")
    # Breaker state is shared in Redis; refresh the gauge on scrape so every replica reports the
    # current state, not just the transitions it happened to observe itself.
    for name in state.provider_names:
        try:
            async with asyncio.timeout(CHECK_TIMEOUT_S):
                current = await state.breaker.state(name)
        except (RedisError, TimeoutError):
            continue
        state.metrics.circuit_state.labels(name).set(STATE_VALUE.get(current, 0))
    return Response(state.metrics.render(), media_type=CONTENT_TYPE_LATEST)

"""Liveness (process up) and readiness (dependencies reachable)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text

from gateway.api.deps import AppState, get_state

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

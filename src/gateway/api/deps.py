"""Application state container and FastAPI dependencies."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from fastapi import Depends, Request
from redis.asyncio import Redis
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from gateway.accounting.pricing import PricingTable
from gateway.api.auth import CachedKeyStore
from gateway.api.errors import GatewayError
from gateway.limits.admission import AdmissionController
from gateway.limits.estimator import Estimator
from gateway.logging.audit_writer import AuditSink, AuditWriter
from gateway.maintenance import Maintenance
from gateway.observability.metrics import Metrics
from gateway.providers.registry import ProviderRegistry
from gateway.routing.circuit_breaker import CircuitBreaker
from gateway.routing.config import RoutingConfig
from gateway.routing.router import Router
from gateway.schemas.internal import TeamContext
from gateway.settings import Settings


@dataclass
class AppState:
    settings: Settings
    redis: Redis
    keys: CachedKeyStore
    routing: RoutingConfig
    pricing: PricingTable
    estimator: Estimator
    admission: AdmissionController
    breaker: CircuitBreaker
    router: Router
    audit: AuditSink
    provider_names: tuple[str, ...] = ()
    metrics: Metrics = field(default_factory=Metrics)
    audit_writer: AuditWriter | None = None
    maintenance: Maintenance | None = None
    registry: ProviderRegistry | None = None
    engine: AsyncEngine | None = None
    session_factory: async_sessionmaker[AsyncSession] | None = None


def get_state(request: Request) -> AppState:
    state: AppState = request.app.state.gateway
    return state


def bearer_token(request: Request) -> str | None:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    token = token.strip()
    return token if scheme.lower() == "bearer" and token else None


async def authenticate(request: Request, state: AppState = Depends(get_state)) -> TeamContext:
    token = bearer_token(request)
    if token is None:
        raise GatewayError(
            401,
            "You didn't provide an API key. Use 'Authorization: Bearer <key>'.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        ctx = await state.keys.resolve(token)
    except (SQLAlchemyError, OSError) as exc:
        raise GatewayError(503, "authentication backend unavailable", type="server_error") from exc
    if ctx is None:
        raise GatewayError(401, "Incorrect API key provided.", code="invalid_api_key")
    return ctx


async def db_session(state: AppState = Depends(get_state)) -> AsyncIterator[AsyncSession]:
    if state.session_factory is None:
        raise GatewayError(503, "database not configured", type="server_error")
    async with state.session_factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise

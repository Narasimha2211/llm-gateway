"""App factory and lifespan wiring.

``create_app(state=...)`` lets tests inject a fully built ``AppState`` (fakeredis, fake providers) and
skip the real lifespan. Production uses ``create_app()``, served by ``uvicorn gateway.main:app``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway import __version__
from gateway.accounting.pricing import PricingTable
from gateway.accounting.tokenizer import load_counter
from gateway.api import routes_admin, routes_chat, routes_health, routes_models
from gateway.api.auth import CachedKeyStore
from gateway.api.deps import AppState
from gateway.api.errors import install_error_handlers
from gateway.db.repositories import DbKeyStore
from gateway.db.session import create_engine, create_session_factory
from gateway.limits.admission import AdmissionController
from gateway.limits.estimator import Estimator
from gateway.logging.audit_writer import AuditWriter, PostgresAuditStore
from gateway.maintenance import Maintenance, refresh_pricing, sync_budgets
from gateway.observability.logging import configure_logging
from gateway.observability.metrics import Metrics
from gateway.observability.tracing import configure_tracing
from gateway.providers.registry import build_registry
from gateway.redis_client import ScriptRegistry, create_redis
from gateway.routing.circuit_breaker import BreakerConfig, CircuitBreaker
from gateway.routing.config import RoutingConfig
from gateway.routing.retry import RetryPolicy
from gateway.routing.router import Router
from gateway.settings import Settings, get_settings

log = logging.getLogger(__name__)


async def _load_db_pricing(factory: async_sessionmaker[AsyncSession]) -> PricingTable:
    async with factory() as session:
        return await PricingTable.from_db(session)


async def _load_pricing(factory: async_sessionmaker[AsyncSession], settings: Settings) -> PricingTable:
    try:
        table = await _load_db_pricing(factory)
        if len(table):
            return table
        log.warning("model_pricing table is empty; using %s", settings.pricing_config_path)
    except (SQLAlchemyError, OSError) as exc:
        log.warning("could not load pricing from Postgres (%s); using %s", exc, settings.pricing_config_path)
    return PricingTable.from_yaml(settings.pricing_config_path)


async def build_state(settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None) -> AppState:
    """``transport`` replaces provider HTTP (end-to-end tests with fake upstreams)."""
    metrics = Metrics()
    redis = create_redis(settings)
    scripts = ScriptRegistry.from_package(on_reload=metrics.script_reloaded)
    try:
        await scripts.load_all(redis)
    except RedisError as exc:  # NOSCRIPT recovery covers it once Redis is back
        log.warning("could not preload Lua scripts: %s", exc)

    engine = create_engine(settings)
    sessions = create_session_factory(engine)
    routing = RoutingConfig.from_yaml(settings.routing_config_path)
    pricing = await _load_pricing(sessions, settings)
    if missing := pricing.missing(routing.targets()):
        raise RuntimeError(f"routing targets without pricing: {[f'{t.provider}/{t.model}' for t in missing]}")

    registry = build_registry(settings, transport=transport)
    estimator = Estimator(
        load_counter(settings.tokenizer),
        pricing,
        safety_factor=settings.estimate_safety_factor,
        default_max_completion_tokens=settings.default_max_completion_tokens,
    )
    breaker = CircuitBreaker(
        redis, scripts, BreakerConfig.from_settings(settings), on_transition=metrics.circuit_transition
    )
    metrics.init_providers(registry)
    audit = AuditWriter(
        PostgresAuditStore(sessions),
        metrics,
        max_queue=settings.audit_queue_max,
        batch_size=settings.audit_batch_size,
        flush_interval_s=settings.audit_flush_interval_s,
        shutdown_timeout_s=settings.audit_shutdown_timeout_s,
    )

    async def budgets() -> object:
        return await sync_budgets(redis, scripts, sessions)

    async def prices() -> object:
        return await refresh_pricing(pricing, lambda: _load_db_pricing(sessions), routing)

    # Redis may have lost spend while we were down: lift counters to Postgres totals before serving.
    try:
        await budgets()
    except (RedisError, SQLAlchemyError, OSError) as exc:
        log.warning("startup budget rehydration skipped: %s", exc)

    return AppState(
        settings=settings,
        redis=redis,
        keys=CachedKeyStore(redis, DbKeyStore(sessions)),
        routing=routing,
        pricing=pricing,
        estimator=estimator,
        admission=AdmissionController(
            redis, scripts, fail_mode=settings.fail_mode, reservation_ttl_s=settings.reservation_ttl_s
        ),
        breaker=breaker,
        router=Router(registry, breaker, RetryPolicy.from_settings(settings), estimator),
        audit=audit,
        provider_names=tuple(registry),
        metrics=metrics,
        audit_writer=audit,
        maintenance=Maintenance(
            {"pricing": (settings.pricing_refresh_s, prices), "budgets": (settings.budget_sync_s, budgets)}
        ),
        registry=registry,
        engine=engine,
        session_factory=sessions,
    )


def start_background(state: AppState) -> None:
    if state.audit_writer is not None:
        state.audit_writer.start()
    if state.maintenance is not None:
        state.maintenance.start()


async def close_state(state: AppState) -> None:
    """Order matters: stop new background work, then drain the audit queue while Postgres is up."""
    if state.maintenance is not None:
        await state.maintenance.stop()
    if state.audit_writer is not None:
        await state.audit_writer.stop()
    if state.registry is not None:
        await state.registry.aclose()
    await state.redis.aclose()
    if state.engine is not None:
        await state.engine.dispose()


def create_app(settings: Settings | None = None, *, state: AppState | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if state is not None:  # injected (tests): caller owns its lifecycle
            app.state.gateway = state
            yield
            return
        cfg = settings or get_settings()
        configure_logging(cfg.log_level, json=cfg.log_json)
        configure_tracing(cfg)
        built = await build_state(cfg)
        start_background(built)
        app.state.gateway = built
        try:
            yield
        finally:
            await close_state(built)

    app = FastAPI(title="LLM Gateway", version=__version__, lifespan=lifespan)
    if state is not None:
        app.state.gateway = state  # also usable without running the lifespan
    install_error_handlers(app)
    for module in (routes_chat, routes_models, routes_health, routes_admin):
        app.include_router(module.router)
    return app


def __getattr__(name: str) -> object:
    # `uvicorn gateway.main:app` without building the app (and reading settings) at import time.
    if name == "app":
        return create_app()
    raise AttributeError(name)

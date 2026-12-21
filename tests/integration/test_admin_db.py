"""Admin API + DB-backed auth against real PostgreSQL (migrated with Alembic).

Uses TEST_DATABASE_URL (a throwaway DB: migrated up and down) or a testcontainer; skipped otherwise.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import fakeredis
import httpx
import pytest
from alembic import command
from alembic.config import Config
from redis.asyncio import Redis

from gateway.api.auth import CachedKeyStore
from gateway.db.repositories import DbKeyStore
from gateway.db.session import create_engine, create_session_factory
from gateway.logging.audit_writer import MemoryAuditSink
from gateway.main import create_app
from tests.fakes import FakeProvider, completion
from tests.unit.api.conftest import ADMIN, build_state

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
H = {"Authorization": f"Bearer {ADMIN}"}


@pytest.fixture(scope="module")
def database_url() -> Iterator[str]:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    cfg = Config(str(ROOT / "alembic.ini"))
    os.environ["GW_DATABASE_URL"] = url
    command.upgrade(cfg, "head")
    try:
        yield url
    finally:
        command.downgrade(cfg, "base")
        os.environ.pop("GW_DATABASE_URL", None)


@pytest.fixture
async def app_client(database_url: str) -> AsyncIterator[tuple[httpx.AsyncClient, dict[str, FakeProvider]]]:
    from gateway.settings import Settings

    redis: Redis = fakeredis.FakeAsyncRedis(server=fakeredis.FakeServer(), decode_responses=True)
    providers = {
        n: FakeProvider(n, complete_script=[completion()]) for n in ("openai", "anthropic", "ollama")
    }
    engine = create_engine(Settings(_env_file=None, database_url=database_url))  # type: ignore[call-arg]
    sessions = create_session_factory(engine)
    state = build_state(redis, providers, None, MemoryAuditSink(), [])  # type: ignore[arg-type]
    state.keys = CachedKeyStore(redis, DbKeyStore(sessions))
    state.session_factory, state.engine = sessions, engine
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(state=state)), base_url="http://gw"
    ) as c:
        yield c, providers
    await engine.dispose()
    await redis.aclose()


async def test_team_key_lifecycle(app_client: tuple[httpx.AsyncClient, dict[str, FakeProvider]]) -> None:
    c, _ = app_client
    name = f"team-{datetime.now(UTC).timestamp()}"

    r = await c.post(
        "/admin/teams",
        json={"name": name, "rpm_limit": 100, "daily_budget_usd": "5.0000", "allowed_models": ["gpt-4o"]},
        headers=H,
    )
    assert r.status_code == 201, r.text
    team = r.json()
    assert team["daily_budget_usd"] == "5.0000"
    assert (await c.post("/admin/teams", json={"name": name}, headers=H)).status_code == 409
    assert (
        await c.post("/admin/teams", json={"name": "x", "allowed_models": ["nope"]}, headers=H)
    ).status_code == 400

    r = await c.post(f"/admin/teams/{team['id']}/keys", json={"name": "ci"}, headers=H)
    assert r.status_code == 201
    key = r.json()
    assert key["key"].startswith("sk-gw-") and key["key_prefix"] == key["key"][:10]

    chat = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
    auth = {"Authorization": f"Bearer {key['key']}"}
    assert (await c.post("/v1/chat/completions", json=chat, headers=auth)).status_code == 200
    assert (
        await c.post("/v1/chat/completions", json=chat | {"model": "local"}, headers=auth)
    ).status_code == 403

    # Limits change → cached TeamContext invalidated → applies on the very next request.
    r = await c.patch(f"/admin/teams/{team['id']}", json={"allowed_models": None}, headers=H)
    assert r.status_code == 200 and r.json()["allowed_models"] is None
    assert (
        await c.post("/v1/chat/completions", json=chat | {"model": "local"}, headers=auth)
    ).status_code == 200

    spend = (await c.get(f"/admin/teams/{team['id']}/spend", headers=H)).json()
    assert spend["daily_budget_usd"] == "5.0000" and spend["day_usd"] != "0"

    # Revocation is immediate (cache invalidated), not after the 60s TTL.
    assert (await c.delete(f"/admin/keys/{key['id']}", headers=H)).status_code == 204
    assert (await c.post("/v1/chat/completions", json=chat, headers=auth)).status_code == 401


async def test_expired_key_rejected(app_client: tuple[httpx.AsyncClient, dict[str, FakeProvider]]) -> None:
    c, _ = app_client
    team = (
        await c.post("/admin/teams", json={"name": f"exp-{datetime.now(UTC).timestamp()}"}, headers=H)
    ).json()
    past = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    key = (await c.post(f"/admin/teams/{team['id']}/keys", json={"expires_at": past}, headers=H)).json()
    r = await c.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": f"Bearer {key['key']}"},
    )
    assert r.status_code == 401


async def test_disabled_team_rejected(app_client: tuple[httpx.AsyncClient, dict[str, FakeProvider]]) -> None:
    c, _ = app_client
    team = (
        await c.post("/admin/teams", json={"name": f"off-{datetime.now(UTC).timestamp()}"}, headers=H)
    ).json()
    key = (await c.post(f"/admin/teams/{team['id']}/keys", json={}, headers=H)).json()
    assert (
        await c.patch(f"/admin/teams/{team['id']}", json={"is_active": False}, headers=H)
    ).status_code == 200
    r = await c.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": f"Bearer {key['key']}"},
    )
    assert r.status_code == 401

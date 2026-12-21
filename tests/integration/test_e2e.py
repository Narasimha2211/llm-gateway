"""End-to-end flows through the production wiring (``build_state``): real provider adapters over httpx
(faked upstreams), real Lua on real Redis, Postgres-backed auth, and the batched audit writer.

Needs a throwaway Redis (``TEST_REDIS_URL`` or testcontainers) and Postgres (``TEST_DATABASE_URL``).
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from redis.asyncio import Redis
from sqlalchemy import func, select

from gateway.accounting.pricing import micro_to_usd, usd_to_micro
from gateway.accounting.tokenizer import HeuristicCounter
from gateway.api.deps import AppState
from gateway.db.models import RequestLog, TeamSpendDaily
from gateway.main import build_state, close_state, create_app, start_background
from gateway.redis_keys import breaker_key, team_keys
from gateway.schemas.internal import Target
from gateway.schemas.openai import ChatCompletionRequest
from gateway.settings import Settings

from .upstream import Upstream

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
ADMIN = "e2e-admin-token"
GPT4O = Target("openai", "gpt-4o")
SONNET = Target("anthropic", "claude-sonnet-4-5")
MESSAGES = [{"role": "user", "content": "Say hello to the integration test suite."}]


@dataclass
class Team:
    id: uuid.UUID
    key: str


@dataclass
class Stack:
    client: httpx.AsyncClient
    state: AppState
    upstream: Upstream

    async def team(self, **limits: Any) -> Team:
        body = {"name": f"e2e-{uuid.uuid4().hex[:10]}", "rpm_limit": 1000, "tpm_limit": 10_000_000} | limits
        h = {"Authorization": f"Bearer {ADMIN}"}
        r = await self.client.post("/admin/teams", json=body, headers=h)
        assert r.status_code == 201, r.text
        tid = r.json()["id"]
        k = await self.client.post(f"/admin/teams/{tid}/keys", json={}, headers=h)
        return Team(uuid.UUID(tid), k.json()["key"])

    async def chat(self, team: Team, **body: Any) -> httpx.Response:
        payload = {"model": "gpt-4o", "messages": MESSAGES} | body
        return await self.client.post(
            "/v1/chat/completions", json=payload, headers={"Authorization": f"Bearer {team.key}"}
        )

    async def spend_micro(self, team: Team) -> int:
        return int(await self.state.redis.get(team_keys(team.id).budget_day) or 0)

    async def logs(self, team: Team, n: int, timeout_s: float = 5.0) -> list[RequestLog]:
        """Wait until the audit writer has persisted ``n`` rows for the team."""
        assert self.state.session_factory is not None
        deadline = time.monotonic() + timeout_s
        while True:
            async with self.state.session_factory() as s:
                rows = list(
                    (
                        await s.execute(
                            select(RequestLog)
                            .where(RequestLog.team_id == team.id)
                            .order_by(RequestLog.created_at)
                        )
                    ).scalars()
                )
            if len(rows) >= n or time.monotonic() > deadline:
                assert len(rows) == n, f"expected {n} audit rows, got {len(rows)}"
                return rows
            await asyncio.sleep(0.05)

    async def assert_reconciled(self, team: Team, n_rows: int) -> None:
        """Redis budget counter == Σ ceil(row cost in µUSD) from Postgres; daily rollup == Σ row cost;
        no reservation left behind."""
        rows = await self.logs(team, n_rows)
        expected_micro = sum(usd_to_micro(r.cost_usd) for r in rows if r.cost_usd is not None)
        assert await self.spend_micro(team) == expected_micro
        assert self.state.session_factory is not None
        async with self.state.session_factory() as s:
            rollup = await s.scalar(
                select(func.coalesce(func.sum(TeamSpendDaily.cost_usd), 0)).where(
                    TeamSpendDaily.team_id == team.id
                )
            )
        assert rollup == sum((r.cost_usd for r in rows if r.cost_usd is not None), Decimal(0))
        assert not [k async for k in self.state.redis.scan_iter(f"gw:resv:{{{team.id}}}:*")]

    def cost_micro(self, target: Target, prompt: int, completion: int) -> int:
        return usd_to_micro(self.state.pricing.cost(target, prompt, completion))


@pytest.fixture
async def stack(database_url: str, real_redis_url: str) -> AsyncIterator[Stack]:
    flush = Redis.from_url(real_redis_url)
    await flush.flushdb()
    await flush.aclose()
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        env="test",
        database_url=database_url,
        redis_url=real_redis_url,
        admin_token=SecretStr(ADMIN),
        openai_api_key=SecretStr("sk-upstream-openai"),
        openai_base_url="http://openai.mock/v1",
        anthropic_api_key=SecretStr("sk-upstream-anthropic"),
        anthropic_base_url="http://anthropic.mock",
        ollama_base_url="http://ollama.mock",
        retry_base_delay_ms=1,
        retry_max_delay_ms=10,
        tokenizer="heuristic",
        audit_flush_interval_s=0.05,
        routing_config_path=ROOT / "config/routing.yaml",
        pricing_config_path=ROOT / "config/pricing.yaml",
    )
    upstream = Upstream()
    state = await build_state(settings, transport=upstream.transport)
    start_background(state)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(state=state)), base_url="http://gw"
    ) as client:
        yield Stack(client, state, upstream)
    await close_state(state)


# --------------------------------------------------------------------------------------- failover
@pytest.mark.parametrize("stream", [False, True])
async def test_openai_503_fails_over_to_anthropic(stack: Stack, stream: bool) -> None:
    team = await stack.team()
    stack.upstream.mode["openai"] = "503"

    r = await stack.chat(team, stream=stream)

    assert r.status_code == 200
    assert r.headers["x-gateway-provider"] == "anthropic"
    assert r.headers["x-gateway-fallbacks"] == "1"
    if stream:
        assert "Hello from the upstream" in "".join(
            json.loads(line[6:])["choices"][0]["delta"].get("content", "")
            for line in r.text.splitlines()
            if line.startswith("data: {") and '"choices":[{' in line
        )
        assert r.text.rstrip().endswith("data: [DONE]")
    else:
        assert r.json()["choices"][0]["message"]["content"] == "Hello from the upstream"
    assert stack.upstream.calls["openai"] == 3  # retried with backoff, then gave up
    assert stack.upstream.calls["anthropic"] == 1

    (row,) = await stack.logs(team, 1)
    assert (row.served_provider, row.fallback_count, row.status) == ("anthropic", 1, "success")
    assert [a["outcome"] for a in row.attempts] == ["error", "error", "error", "success"]
    assert row.cost_usd == stack.state.pricing.cost(SONNET, 20, 4)  # billed at the served price
    await stack.assert_reconciled(team, 1)


async def test_breaker_opens_skips_then_half_open_probe_closes(stack: Stack) -> None:
    team = await stack.team()
    up, redis, key = stack.upstream, stack.state.redis, breaker_key("openai")
    up.mode["openai"] = "503"

    # 2 requests x 3 attempts: the 5th consecutive failure opens the breaker mid-request.
    for _ in range(2):
        assert (await stack.chat(team)).headers["x-gateway-provider"] == "anthropic"
    assert up.calls["openai"] == 5
    assert await redis.hget(key, "state") == "open"

    # OPEN: OpenAI is skipped without a single call.
    r = await stack.chat(team)
    assert r.headers["x-gateway-provider"] == "anthropic"
    assert up.calls["openai"] == 5

    # Cooldown elapses (moved back on the server clock's timeline); OpenAI has recovered.
    opened = int(await redis.hget(key, "opened_at_ms") or 0)
    cooldown = int(await redis.hget(key, "cooldown_ms") or 0)
    await redis.hset(key, "opened_at_ms", opened - cooldown - 1)
    up.mode["openai"] = "ok"

    r = await stack.chat(team)  # the half-open probe
    assert r.headers["x-gateway-provider"] == "openai"
    assert up.calls["openai"] == 6
    assert await redis.hget(key, "state") == "closed"
    assert (await stack.chat(team)).headers["x-gateway-provider"] == "openai"

    metrics = stack.state.metrics.registry
    assert (
        metrics.get_sample_value(
            "llm_circuit_transitions_total",
            {"provider": "openai", "from_state": "closed", "to_state": "open"},
        )
        == 1
    )
    assert (
        metrics.get_sample_value(
            "llm_circuit_transitions_total",
            {"provider": "openai", "from_state": "half_open", "to_state": "closed"},
        )
        == 1
    )
    await stack.assert_reconciled(team, 5)


async def test_client_400_is_not_retried_or_failed_over_and_refunds(stack: Stack) -> None:
    team = await stack.team()
    stack.upstream.mode["openai"] = "400"

    r = await stack.chat(team)

    assert r.status_code == 400
    assert r.json()["error"]["code"] == "context_length_exceeded"
    assert (stack.upstream.calls["openai"], stack.upstream.calls["anthropic"]) == (1, 0)
    assert await stack.spend_micro(team) == 0
    assert await stack.state.redis.hget(breaker_key("openai"), "failures") in (None, "0")
    (row,) = await stack.logs(team, 1)
    assert (row.status, row.http_status) == ("client_error", 400)


# ------------------------------------------------------------------------------- mid-stream crash
async def test_mid_stream_crash_bills_only_delivered_tokens(stack: Stack) -> None:
    team = await stack.team()
    stack.upstream.mode["openai"] = "crash"  # role chunk, "Hello", " from", then connection reset

    r = await stack.chat(team, stream=True, stream_options={"include_usage": True})

    assert r.status_code == 200
    data = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    assert data[-1] == "[DONE]"
    err = json.loads(data[-2])
    assert err["choices"][0]["finish_reason"] == "error" and err["error"]["type"] == "upstream_error"
    usage = json.loads(data[-3])["usage"]
    delivered = HeuristicCounter().count("Hello from")
    assert usage["completion_tokens"] == delivered
    assert stack.upstream.calls["anthropic"] == 0  # bytes were sent: no failover

    req = ChatCompletionRequest.model_validate({"model": "gpt-4o", "messages": MESSAGES})
    chain = stack.state.routing.resolve("gpt-4o")
    assert chain is not None
    est_prompt = stack.state.estimator.estimate(req, chain).prompt_tokens
    assert usage["prompt_tokens"] == est_prompt
    assert await stack.spend_micro(team) == stack.cost_micro(GPT4O, est_prompt, delivered)

    (row,) = await stack.logs(team, 1)
    assert (row.status, row.usage_source, row.completion_tokens) == ("partial_stream", "estimated", delivered)
    assert row.attempts[-1]["outcome"] == "error_mid_stream"
    assert await stack.state.redis.hget(breaker_key("openai"), "failures") == "1"
    await stack.assert_reconciled(team, 1)


# ------------------------------------------------------------------------------- limits & budgets
async def test_rpm_limit_429_with_retry_after(stack: Stack) -> None:
    team = await stack.team(rpm_limit=2)
    assert [(await stack.chat(team)).status_code for _ in range(2)] == [200, 200]

    r = await stack.chat(team)

    assert r.status_code == 429
    assert r.json()["error"]["code"] == "rpm_exceeded"
    assert 1 <= int(r.headers["retry-after"]) <= 30  # one token refills in 30s at 2 rpm
    assert stack.upstream.calls["openai"] == 2
    await stack.assert_reconciled(team, 3)


async def test_daily_budget_402_once_spent(stack: Stack) -> None:
    """Sequential requests: each is admitted only while spent + its worst-case reservation fits."""
    reserve = reservation_micro(stack)
    actual = stack.cost_micro(GPT4O, 20, 4)
    budget = micro_to_usd(reserve + 10 * actual).quantize(Decimal("0.0001"), rounding=ROUND_FLOOR)
    expected_ok = (usd_to_micro(budget) - reserve) // actual + 1
    team = await stack.team(daily_budget_usd=str(budget))

    statuses = [(await stack.chat(team)).status_code for _ in range(expected_ok + 3)]

    assert statuses == [200] * expected_ok + [402] * 3
    r = await stack.chat(team)
    assert (r.json()["error"]["type"], r.json()["error"]["code"]) == (
        "insufficient_quota",
        "budget_daily_exceeded",
    )
    assert await stack.spend_micro(team) == expected_ok * actual <= usd_to_micro(budget)
    await stack.assert_reconciled(team, expected_ok + 4)


def reservation_micro(stack: Stack) -> int:
    req = ChatCompletionRequest.model_validate({"model": "gpt-4o", "messages": MESSAGES})
    chain = stack.state.routing.resolve("gpt-4o")
    assert chain is not None
    return stack.state.estimator.estimate(req, chain).cost_micro


async def test_concurrent_admission_race_never_overspends(stack: Stack) -> None:
    """20 requests at once against a budget that fits exactly 5 worst-case reservations. Upstream is
    slow, so every admit happens before any settle: exactly 5 get in, the rest get 402."""
    reserve = reservation_micro(stack)
    budget = micro_to_usd(5 * reserve + reserve // 2).quantize(Decimal("0.0001"), rounding=ROUND_CEILING)
    assert usd_to_micro(budget) < 6 * reserve
    team = await stack.team(daily_budget_usd=str(budget))
    stack.upstream.delay_s = 0.3

    results = await asyncio.gather(*(stack.chat(team) for _ in range(20)))

    statuses = sorted(r.status_code for r in results)
    assert statuses == [200] * 5 + [402] * 15
    spent = await stack.spend_micro(team)
    assert spent == 5 * stack.cost_micro(GPT4O, 20, 4) <= usd_to_micro(budget)
    await stack.assert_reconciled(team, 20)

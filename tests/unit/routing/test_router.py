"""Router + Redis-backed circuit breaker orchestration (fakeredis running the real Lua scripts)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from decimal import Decimal

import fakeredis
import pytest
from redis.asyncio import Redis

from gateway.accounting.pricing import ModelPrice, PricingTable
from gateway.accounting.tokenizer import HeuristicCounter
from gateway.limits.estimator import Estimator
from gateway.providers.errors import (
    ClientRequestError,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderUnavailableError,
)
from gateway.redis_client import ScriptRegistry
from gateway.redis_keys import breaker_key
from gateway.routing.circuit_breaker import BreakerConfig, CircuitBreaker
from gateway.routing.retry import Deadline, RetryPolicy
from gateway.routing.router import AllTargetsFailedError, NoEligibleTargetError, Router, fallback_count
from gateway.schemas.internal import Target
from gateway.schemas.openai import ChatCompletionRequest
from tests.fakes import Delay, FakeProvider, completion, stream_script

A = Target("openai", "gpt-4o")
B = Target("anthropic", "claude-sonnet-4-5")
C = Target("ollama", "llama3.1:8b")
CHAIN = (A, B, C)
PRICES = PricingTable({t: ModelPrice(Decimal(1), Decimal(1), 100_000) for t in CHAIN})
POLICY = RetryPolicy(max_attempts=3, base_delay_s=0.1, max_delay_s=2.0)
CB = BreakerConfig(failure_threshold=3, window_ms=30_000, base_cooldown_ms=15_000, max_cooldown_ms=60_000)


def unavailable(p: str = "openai", **kw: object) -> ProviderUnavailableError:
    return ProviderUnavailableError(p, "503 down", status_code=503, **kw)  # type: ignore[arg-type]


REQ = ChatCompletionRequest.model_validate(
    {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
)


@pytest.fixture
async def redis() -> AsyncIterator[Redis]:
    r = fakeredis.FakeAsyncRedis(server=fakeredis.FakeServer(), decode_responses=True)
    yield r
    await r.aclose()


class Harness:
    def __init__(self, redis: Redis) -> None:
        self.redis = redis
        self.transitions: list[tuple[str, str, str]] = []
        self.breaker = CircuitBreaker(
            redis, ScriptRegistry.from_package(), CB, on_transition=lambda *t: self.transitions.append(t)
        )
        self.sleeps: list[float] = []
        self.providers: dict[str, FakeProvider] = {}
        self.estimator = Estimator(
            HeuristicCounter(), PRICES, safety_factor=Decimal(1), default_max_completion_tokens=10
        )

    def add(self, p: FakeProvider) -> FakeProvider:
        self.providers[p.name] = p
        return p

    def router(self) -> Router:
        async def sleep(s: float) -> None:
            self.sleeps.append(s)

        return Router(self.providers, self.breaker, POLICY, self.estimator, sleep=sleep, rand=lambda: 0.5)

    def est(self, req: ChatCompletionRequest = REQ):  # type: ignore[no-untyped-def]
        return self.estimator.estimate(req, CHAIN)

    async def complete(self, req: ChatCompletionRequest = REQ, deadline: float = 30):  # type: ignore[no-untyped-def]
        return await self.router().complete(req, CHAIN, self.est(req), Deadline(deadline))

    async def cb_state(self, provider: str) -> str:
        return await self.breaker.state(provider)


@pytest.fixture
def h(redis: Redis) -> Harness:
    return Harness(redis)


# ----------------------------------------------------------------------------------------- complete
async def test_happy_path_uses_first_target(h: Harness) -> None:
    a = h.add(FakeProvider("openai", complete_script=[completion()]))
    b = h.add(FakeProvider("anthropic", complete_script=[completion()]))

    res = await h.complete()

    assert res.target == A and a.models == ["gpt-4o"] and b.calls == 0
    assert [x.outcome for x in res.attempts] == ["success"]
    assert fallback_count(res.attempts, res.target) == 0


async def test_retryable_errors_back_off_then_fall_back(h: Harness) -> None:
    a = h.add(
        FakeProvider(
            "openai",
            complete_script=[ProviderUnavailableError("openai", "down")] * 2
            + [ProviderUnavailableError("openai", "down")],
        )
    )
    h.add(FakeProvider("anthropic", complete_script=[completion(model="claude")]))
    h.breaker.config = BreakerConfig(failure_threshold=10)  # keep the breaker out of this test

    res = await h.complete()

    assert a.calls == 3  # max_attempts per target
    assert res.target == B
    assert h.sleeps == pytest.approx([0.05, 0.1])  # full jitter with rand=0.5: 0.5*0.1, 0.5*0.2
    assert [x.outcome for x in res.attempts] == ["error", "error", "error", "success"]
    assert [x.retry_n for x in res.attempts[:3]] == [0, 1, 2]
    assert fallback_count(res.attempts, res.target) == 1


async def test_retry_after_honoured_and_long_one_triggers_immediate_fallback(h: Harness) -> None:
    a = h.add(
        FakeProvider(
            "openai",
            complete_script=[
                ProviderRateLimitError("openai", "slow", retry_after_s=1.5),
                ProviderRateLimitError("openai", "slow", retry_after_s=30),
            ],
        )
    )
    h.add(FakeProvider("anthropic", complete_script=[completion()]))

    res = await h.complete()

    assert h.sleeps == [1.5]  # first Retry-After honoured exactly; 30s > max_delay → fall back now
    assert a.calls == 2 and res.target == B


async def test_client_error_is_raised_without_retry_or_fallback(h: Harness) -> None:
    a = h.add(FakeProvider("openai", complete_script=[ClientRequestError("openai", "bad", status_code=400)]))
    b = h.add(FakeProvider("anthropic", complete_script=[completion()]))

    with pytest.raises(ClientRequestError):
        await h.complete()

    assert a.calls == 1 and b.calls == 0 and h.sleeps == []
    # A 4xx proves the provider is up: it must not count toward the breaker.
    assert await h.redis.hget(breaker_key("openai"), "failures") in (None, "0")


async def test_fallback_class_error_skips_retries(h: Harness) -> None:
    a = h.add(
        FakeProvider("openai", complete_script=[ProviderAuthError("openai", "bad key", status_code=401)])
    )
    h.add(FakeProvider("anthropic", complete_script=[completion()]))

    res = await h.complete()

    assert a.calls == 1 and h.sleeps == [] and res.target == B


async def test_breaker_opens_mid_retry_loop_and_stops_retrying(h: Harness) -> None:
    h.breaker.config = BreakerConfig(failure_threshold=2, base_cooldown_ms=15_000)
    a = h.add(FakeProvider("openai", complete_script=[unavailable()]))
    h.add(FakeProvider("anthropic", complete_script=[completion()]))

    res = await h.complete()

    assert a.calls == 2  # 2nd failure opened the breaker → no 3rd attempt
    assert res.target == B
    assert ("openai", "closed", "open") in h.transitions


async def test_open_breaker_bypasses_provider_with_zero_calls(h: Harness) -> None:
    a = h.add(FakeProvider("openai", complete_script=[unavailable()]))
    h.add(FakeProvider("anthropic", complete_script=[completion()]))
    for _ in range(CB.failure_threshold):
        await h.breaker.record("openai", success=False)
    assert await h.cb_state("openai") == "open"

    res = await h.complete()

    assert a.calls == 0
    assert res.attempts[0].outcome == "skipped_breaker"
    assert res.target == B
    assert fallback_count(res.attempts, res.target) == 1


async def test_half_open_probe_success_closes_breaker(h: Harness) -> None:
    a = h.add(FakeProvider("openai", complete_script=[completion()]))
    for _ in range(CB.failure_threshold):
        await h.breaker.record("openai", success=False)
    # Simulate the cooldown elapsing.
    opened = int(await h.redis.hget(breaker_key("openai"), "opened_at_ms") or 0)
    await h.redis.hset(breaker_key("openai"), "opened_at_ms", opened - CB.base_cooldown_ms)

    res = await h.complete()

    assert a.calls == 1 and res.target == A
    assert await h.cb_state("openai") == "closed"
    assert ("openai", "open", "half_open") in h.transitions
    assert ("openai", "half_open", "closed") in h.transitions


async def test_all_targets_fail(h: Harness) -> None:
    for name in ("openai", "anthropic", "ollama"):
        h.add(FakeProvider(name, complete_script=[ProviderAuthError(name, "nope", status_code=401)]))

    with pytest.raises(AllTargetsFailedError) as info:
        await h.complete()

    assert [a.provider for a in info.value.attempts] == ["openai", "anthropic", "ollama"]
    assert isinstance(info.value.last_error, ProviderAuthError)
    assert not info.value.deadline_exceeded


async def test_all_breakers_open_reports_earliest_reopen(h: Harness) -> None:
    for name in ("openai", "anthropic", "ollama"):
        h.add(FakeProvider(name, complete_script=[completion()]))
        for _ in range(CB.failure_threshold):
            await h.breaker.record(name, success=False)

    with pytest.raises(AllTargetsFailedError) as info:
        await h.complete()

    assert all(a.outcome == "skipped_breaker" for a in info.value.attempts)
    assert info.value.retry_after_s is not None and 14 < info.value.retry_after_s <= 15
    assert sum(p.calls for p in h.providers.values()) == 0


async def test_deadline_exceeded_stops_everything(h: Harness) -> None:
    import asyncio

    class Slow(FakeProvider):
        async def complete(self, req, model):  # type: ignore[no-untyped-def]
            self.calls += 1
            await asyncio.sleep(1)
            return completion()

    a = h.add(Slow("openai"))
    b = h.add(FakeProvider("anthropic", complete_script=[completion()]))

    with pytest.raises(AllTargetsFailedError) as info:
        await h.complete(deadline=0.05)

    assert info.value.deadline_exceeded
    assert a.calls == 1 and b.calls == 0


async def test_ineligible_targets_are_skipped_without_network(h: Harness) -> None:
    a = h.add(FakeProvider("openai", complete_script=[completion()], unsupported=["n>1"]))
    b = h.add(FakeProvider("anthropic", complete_script=[completion()]))
    # ollama not configured at all

    res = await h.complete()

    assert a.calls == 0 and b.calls == 1 and res.target == B
    assert res.attempts[0].outcome == "skipped_unsupported"
    assert fallback_count(res.attempts, res.target) == 0  # static skips aren't failovers


async def test_no_eligible_target_is_client_fixable(h: Harness) -> None:
    for name in ("openai", "anthropic", "ollama"):
        h.add(FakeProvider(name, complete_script=[completion()], unsupported=["logprobs"]))
    with pytest.raises(NoEligibleTargetError) as info:
        await h.complete()
    assert info.value.client_fixable


async def test_no_configured_provider_is_not_client_fixable(h: Harness) -> None:
    with pytest.raises(NoEligibleTargetError) as info:
        await h.complete()
    assert not info.value.client_fixable


async def test_context_window_filter(h: Harness) -> None:
    small = Target("ollama", "tiny")
    h.estimator = Estimator(
        HeuristicCounter(),
        PricingTable(
            {small: ModelPrice(Decimal(0), Decimal(0), 50), A: ModelPrice(Decimal(1), Decimal(1), 100_000)}
        ),
        safety_factor=Decimal(1),
        default_max_completion_tokens=10,
    )
    o = h.add(FakeProvider("ollama", complete_script=[completion()]))
    h.add(FakeProvider("openai", complete_script=[completion()]))
    req = REQ.model_copy(update={"max_tokens": 100})

    res = await h.router().complete(req, (small, A), h.estimator.estimate(req, (small, A)), Deadline(30))

    assert o.calls == 0 and res.target == A
    assert res.attempts[0].outcome == "skipped_context"


# ------------------------------------------------------------------------------------------- stream
async def collect(h: Harness, req: ChatCompletionRequest = REQ) -> tuple[list[str], object]:
    routed = await h.router().open_stream(req, CHAIN, h.est(req), Deadline(30))
    texts = [c.choices[0].delta.content or "" for c in [x async for x in routed.chunks()] if c.choices]
    return texts, routed


async def test_stream_failure_after_role_chunk_is_transparent_failover(h: Harness) -> None:
    # OpenAI sends its role preamble and then dies before any token: the client must never see it.
    a = h.add(
        FakeProvider(
            "openai", stream_scripts=[stream_script([], cid="A", fail_after=ProviderAuthError("openai", "x"))]
        )
    )
    h.add(FakeProvider("anthropic", stream_scripts=[stream_script(["Hel", "lo"], cid="B")]))

    routed = await h.router().open_stream(REQ, CHAIN, h.est(), Deadline(30))
    chunks = [c async for c in routed.chunks()]

    assert routed.target == B
    assert {c.id for c in chunks} == {"B"}
    assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "Hello"
    assert a.closed_streams == 1  # the abandoned upstream stream was closed
    assert chunks[-1].is_usage_only


async def test_stream_error_before_first_chunk_retries_then_falls_back(h: Harness) -> None:
    h.breaker.config = BreakerConfig(failure_threshold=10)
    h.add(FakeProvider("openai", stream_scripts=[unavailable()]))
    h.add(FakeProvider("anthropic", stream_scripts=[stream_script(["ok"])]))

    texts, routed = await collect(h)

    assert "".join(texts) == "ok"
    assert [a.outcome for a in routed.attempts] == ["error", "error", "error", "success"]  # type: ignore[attr-defined]


async def test_stream_mid_stream_failure_propagates_and_trips_breaker_accounting(h: Harness) -> None:
    h.add(FakeProvider("openai", stream_scripts=[stream_script(["Hello", " wor"], fail_after=unavailable())]))
    h.add(FakeProvider("anthropic", stream_scripts=[stream_script(["never"])]))

    routed = await h.router().open_stream(REQ, CHAIN, h.est(), Deadline(30))
    got: list[str] = []
    with pytest.raises(ProviderUnavailableError):
        async for c in routed.chunks():
            got.append(c.choices[0].delta.content or "" if c.choices else "")

    assert "".join(got) == "Hello wor"
    assert routed.target == A  # no failover after commit
    assert routed.attempts[-1].outcome == "error_mid_stream"
    assert await h.redis.hget(breaker_key("openai"), "failures") == "1"


async def test_stream_that_ends_without_output_fails_over(h: Harness) -> None:
    from gateway.providers.base import ChunkFactory

    empty = [ChunkFactory("A", "m").delta(role=True, content="")]
    h.add(FakeProvider("openai", stream_scripts=[empty]))
    h.add(FakeProvider("anthropic", stream_scripts=[stream_script(["fine"])]))
    h.breaker.config = BreakerConfig(failure_threshold=10)

    texts, routed = await collect(h)

    assert "".join(texts) == "fine"
    assert routed.attempts[0].error_kind == "bad_response"  # type: ignore[attr-defined]


async def test_stream_closing_early_closes_upstream(h: Harness) -> None:
    script = stream_script(["a", "b"])
    script.insert(2, Delay(5))  # role, "a", <stall>, "b", ...
    a = h.add(FakeProvider("openai", stream_scripts=[script]))

    routed = await h.router().open_stream(REQ, CHAIN, h.est(), Deadline(30))
    it = routed.chunks()
    await anext(it)
    await it.aclose()

    assert a.closed_streams == 1

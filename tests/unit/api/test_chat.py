"""End-to-end through the HTTP layer with fake providers and fakeredis (real Lua)."""

from __future__ import annotations

import asyncio
import contextlib
import json
from decimal import Decimal
from typing import Any

import pytest

from gateway.accounting.pricing import usd_to_micro
from gateway.accounting.tokenizer import HeuristicCounter
from gateway.providers.errors import (
    ClientRequestError,
    ProviderAuthError,
    ProviderUnavailableError,
)
from gateway.redis_keys import breaker_key
from gateway.schemas.internal import Target
from gateway.schemas.openai import Usage
from tests.fakes import Delay, completion, stream_script

from .conftest import KEY, Gateway

GPT4O = Target("openai", "gpt-4o")
SONNET = Target("anthropic", "claude-sonnet-4-5")


def events(body: str) -> list[Any]:
    """Parse an SSE body into JSON payloads ('[DONE]' kept as a string)."""
    out: list[Any] = []
    for block in body.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                data = line[6:]
                out.append(data if data == "[DONE]" else json.loads(data))
    return out


def micro(g: Gateway, target: Target, prompt: int, completion_tokens: int) -> int:
    return usd_to_micro(g.state.pricing.cost(target, prompt, completion_tokens))


# -------------------------------------------------------------------------------------------- auth
async def test_missing_key_is_401_openai_envelope(gw: Gateway) -> None:
    r = await gw.client.post("/v1/chat/completions", json={"model": "gpt-4o", "messages": []})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"
    assert set(r.json()["error"]) >= {"message", "type", "param", "code"}


async def test_wrong_key_is_401(gw: Gateway) -> None:
    r = await gw.chat(key="sk-gw-nope")
    assert r.status_code == 401


async def test_unknown_model_404_and_disallowed_403(gw: Gateway) -> None:
    assert (await gw.chat(model="gpt-9")).json()["error"]["code"] == "model_not_found"
    gw.add_team("sk-gw-limited", allowed_models=("local",))
    r = await gw.chat(key="sk-gw-limited", model="gpt-4o")
    assert r.status_code == 403
    assert gw.audit.records[-1].status == "client_error"


async def test_validation_error_is_400(gw: Gateway) -> None:
    r = await gw.chat(messages=[])
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"


async def test_models_lists_only_allowed_aliases(gw: Gateway) -> None:
    gw.add_team("sk-gw-limited", allowed_models=("local", "gpt-4o"))
    r = await gw.client.get("/v1/models", headers=gw.auth("sk-gw-limited"))
    assert [m["id"] for m in r.json()["data"]] == ["gpt-4o", "local"]


# ------------------------------------------------------------------------------------- non-stream
async def test_non_stream_success_settles_actual_cost(gw: Gateway) -> None:
    gw.providers["openai"].complete_script = [
        completion("hello!", model="gpt-4o-2024", prompt=12, completion_tokens=7)
    ]

    r = await gw.chat()

    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "hello!"
    assert r.headers["x-gateway-provider"] == "openai"
    assert r.headers["x-gateway-fallbacks"] == "0"
    assert r.headers["x-ratelimit-remaining-requests"] == "999"
    assert await gw.spend() == micro(gw, GPT4O, 12, 7)  # reservation reconciled to actual usage
    rec = gw.audit.records[-1]
    assert (rec.status, rec.served_provider, rec.prompt_tokens, rec.completion_tokens) == (
        "success",
        "openai",
        12,
        7,
    )
    assert rec.usage_source == "provider"
    assert rec.cost_usd == gw.state.pricing.cost(GPT4O, 12, 7)


async def test_non_stream_fallback_on_503(gw: Gateway) -> None:
    gw.providers["openai"].complete_script = [ProviderUnavailableError("openai", "down", status_code=503)]
    gw.providers["anthropic"].complete_script = [completion("from claude", prompt=20, completion_tokens=3)]

    r = await gw.chat()

    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "from claude"
    assert r.headers["x-gateway-provider"] == "anthropic"
    assert r.headers["x-gateway-fallbacks"] == "1"
    assert gw.providers["openai"].calls == 3 and len(gw.sleeps) == 2
    assert await gw.spend() == micro(gw, SONNET, 20, 3)  # billed at the *served* provider's price
    assert gw.audit.records[-1].fallback_count == 1


async def test_provider_client_error_returned_without_fallback_and_refunded(gw: Gateway) -> None:
    gw.providers["openai"].complete_script = [
        ClientRequestError("openai", "context too long", status_code=400, code="context_length_exceeded")
    ]

    r = await gw.chat()

    assert r.status_code == 400
    assert r.json()["error"]["code"] == "context_length_exceeded"
    assert r.json()["error"]["provider"] == "openai"
    assert gw.providers["anthropic"].calls == 0
    assert await gw.spend() == 0


async def test_all_providers_fail_503_with_attempts_and_refund(gw: Gateway) -> None:
    for p in gw.providers.values():
        p.complete_script = [ProviderAuthError(p.name, "bad key", status_code=401)]

    r = await gw.chat()

    assert r.status_code == 503
    err = r.json()["error"]
    assert err["code"] == "all_providers_failed"
    assert [a["provider"] for a in err["attempts"]] == ["openai", "anthropic", "ollama"]
    assert await gw.spend() == 0
    assert gw.audit.records[-1].status == "upstream_error"


async def test_unsupported_everywhere_is_400(gw: Gateway) -> None:
    for p in gw.providers.values():
        p.unsupported = ["logprobs"]
    r = await gw.chat(logprobs=True)
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_request"


# ---------------------------------------------------------------------------------------- limits
async def test_rpm_limit_returns_429_with_retry_after(gw: Gateway) -> None:
    gw.add_team("sk-gw-slow", rpm_limit=1)
    gw.providers["openai"].complete_script = [completion()]
    assert (await gw.chat(key="sk-gw-slow")).status_code == 200

    r = await gw.chat(key="sk-gw-slow")

    assert r.status_code == 429
    assert r.json()["error"]["code"] == "rpm_exceeded"
    assert 55 <= int(r.headers["retry-after"]) <= 60
    assert gw.audit.records[-1].status == "rate_limited"


async def test_daily_budget_returns_402(gw: Gateway) -> None:
    gw.add_team("sk-gw-broke", daily_budget_usd=Decimal("0.0001"))
    r = await gw.chat(key="sk-gw-broke")
    assert r.status_code == 402
    assert r.json()["error"]["code"] == "budget_daily_exceeded"
    assert gw.providers["openai"].calls == 0


# ---------------------------------------------------------------------------------------- stream
async def test_stream_success_hides_usage_chunk_unless_requested(gw: Gateway) -> None:
    gw.providers["openai"].stream_scripts = [stream_script(["Hel", "lo"], prompt=9, completion_tokens=2)]

    r = await gw.chat(stream=True)

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-accel-buffering"] == "no"
    ev = events(r.text)
    assert ev[-1] == "[DONE]"
    payloads = ev[:-1]
    assert "".join(p["choices"][0]["delta"].get("content", "") for p in payloads) == "Hello"
    assert all(p["choices"] for p in payloads)  # usage-only chunk not forwarded
    assert all("finish_reason" in p["choices"][0] for p in payloads)
    assert await gw.spend() == micro(gw, GPT4O, 9, 2)
    assert gw.audit.records[-1].usage_source == "provider"
    assert gw.audit.records[-1].ttft_ms is not None


async def test_stream_include_usage_forwards_usage_chunk(gw: Gateway) -> None:
    gw.providers["openai"].stream_scripts = [stream_script(["x"], prompt=9, completion_tokens=1)]
    ev = events((await gw.chat(stream=True, stream_options={"include_usage": True})).text)
    assert ev[-2]["choices"] == [] and ev[-2]["usage"]["total_tokens"] == 10


async def test_stream_transparent_failover_before_first_token(gw: Gateway) -> None:
    gw.providers["openai"].stream_scripts = [ProviderUnavailableError("openai", "down", status_code=503)]
    gw.providers["anthropic"].stream_scripts = [
        stream_script(["claude here"], cid="chatcmpl-B", prompt=5, completion_tokens=2)
    ]

    r = await gw.chat(stream=True)

    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "anthropic"
    ev = events(r.text)
    assert {p["id"] for p in ev[:-1]} == {"chatcmpl-B"}
    assert ev[-1] == "[DONE]"


async def test_stream_all_fail_is_a_real_http_error_not_a_200_stream(gw: Gateway) -> None:
    for p in gw.providers.values():
        p.stream_scripts = [ProviderAuthError(p.name, "nope", status_code=401)]
    r = await gw.chat(stream=True)
    assert r.status_code == 503
    assert await gw.spend() == 0


async def test_mid_stream_crash_emits_error_chunk_done_and_bills_only_delivered(gw: Gateway) -> None:
    crash = ProviderUnavailableError("openai", "connection reset", partial_usage=Usage.of(20, 0))
    gw.providers["openai"].stream_scripts = [stream_script(["Hello", " wor"], fail_after=crash)]

    r = await gw.chat(stream=True, stream_options={"include_usage": True})

    assert r.status_code == 200
    ev = events(r.text)
    assert ev[-1] == "[DONE]"
    err_chunk = ev[-2]
    assert err_chunk["choices"][0]["finish_reason"] == "error"
    assert err_chunk["error"]["type"] == "upstream_error"
    assert "connection reset" in err_chunk["error"]["message"]
    usage_chunk = ev[-3]
    delivered = HeuristicCounter().count("Hello wor")
    assert usage_chunk["usage"] == {
        "prompt_tokens": 20,
        "completion_tokens": delivered,
        "total_tokens": 20 + delivered,
    }
    assert gw.providers["anthropic"].calls == 0  # no failover once tokens were sent

    assert await gw.spend() == micro(gw, GPT4O, 20, delivered)
    rec = gw.audit.records[-1]
    assert (rec.status, rec.usage_source, rec.completion_tokens) == ("partial_stream", "estimated", delivered)
    assert rec.attempts[-1].outcome == "error_mid_stream"
    assert await gw.redis.hget(breaker_key("openai"), "failures") == "1"


async def test_keepalive_ping_during_long_gap(gw: Gateway) -> None:
    gw.state.settings = gw.state.settings.model_copy(update={"sse_keepalive_s": 0.02})
    script = stream_script(["a", "b"])
    script.insert(2, Delay(0.1))
    gw.providers["openai"].stream_scripts = [script]

    r = await gw.chat(stream=True)

    assert ": ping" in r.text
    assert "".join(p["choices"][0]["delta"].get("content", "") for p in events(r.text)[:-1]) == "ab"


async def test_client_disconnect_closes_upstream_and_bills_delivered_tokens(gw: Gateway) -> None:
    """Drive the ASGI app by hand so the client can 'disconnect' after the first body chunk."""
    script = stream_script(["Hello", " world"])
    script.insert(2, Delay(5))  # upstream stalls after "Hello"; the client leaves meanwhile
    gw.providers["openai"].stream_scripts = [script]

    body = json.dumps(
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    ).encode()
    sent: list[dict[str, Any]] = []
    got_content = asyncio.Event()
    delivered_request = False

    async def receive() -> dict[str, Any]:
        nonlocal delivered_request
        if not delivered_request:
            delivered_request = True
            return {"type": "http.request", "body": body, "more_body": False}
        await got_content.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)
        if message["type"] == "http.response.body" and b"Hello" in message.get("body", b""):
            got_content.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "server": ("gw", 80),
        "client": ("test", 1),
        "headers": [
            (b"authorization", f"Bearer {gw.auth()['Authorization'][7:]}".encode()),
            (b"content-type", b"application/json"),
        ],
    }
    app = gw.client._transport.app  # type: ignore[attr-defined]
    await asyncio.wait_for(app(scope, receive, send), timeout=3)

    assert gw.providers["openai"].closed_streams == 1  # upstream closed promptly, not after the 5s stall
    rec = gw.audit.records[-1]
    assert rec.status == "client_disconnect"
    delivered = HeuristicCounter().count("Hello")
    assert rec.completion_tokens == delivered
    est_prompt = rec.prompt_tokens
    assert est_prompt is not None
    assert await gw.spend() == micro(gw, GPT4O, est_prompt, delivered)


# ---------------------------------------------------------------------------------------- health
async def test_health(gw: Gateway) -> None:
    assert (await gw.client.get("/healthz")).json() == {"status": "ok"}
    r = await gw.client.get("/readyz")
    assert r.status_code == 200
    assert r.json()["checks"] == {"redis": "ok"}
    assert r.json()["circuit_breakers"] == {"openai": "closed", "anthropic": "closed", "ollama": "closed"}


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 401),
        ({"Authorization": "Bearer wrong"}, 401),
        ({"Authorization": "Bearer admin-secret-token"}, 503),
    ],
)
async def test_admin_auth(gw: Gateway, headers: dict[str, str], status: int) -> None:
    # 503 with the right token: auth passed, but this test app has no database configured.
    assert (await gw.client.get("/admin/teams", headers=headers)).status_code == status


async def test_admin_uses_constant_time_compare(gw: Gateway, monkeypatch: pytest.MonkeyPatch) -> None:
    import gateway.api.routes_admin as admin

    calls: list[tuple[bytes, bytes]] = []
    real = admin.hmac.compare_digest

    def spy(a: bytes, b: bytes) -> bool:
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(admin.hmac, "compare_digest", spy)
    await gw.client.get("/admin/teams", headers={"Authorization": "Bearer guess"})
    assert calls == [(b"guess", b"admin-secret-token")]


async def test_admin_disabled_without_token(gw: Gateway) -> None:
    gw.state.settings = gw.state.settings.model_copy(
        update={"admin_token": gw.state.settings.admin_token.__class__("")}
    )
    r = await gw.client.get("/admin/teams", headers={"Authorization": "Bearer "})
    assert r.status_code == 403 and r.json()["error"]["code"] == "admin_disabled"


async def test_concurrent_requests_each_reserve_and_bill(gw: Gateway) -> None:
    """Reservation ids are server-generated per request; overlapping requests must both be billed
    (a shared id would let the second ride on admit.lua's 'duplicate' idempotency for free)."""
    script = stream_script(["ok"], prompt=10, completion_tokens=1)
    script.insert(1, Delay(0.05))  # keep both requests in flight at the same time
    gw.providers["openai"].stream_scripts = [script]

    r1, r2 = await asyncio.gather(gw.chat(stream=True), gw.chat(stream=True))

    assert r1.status_code == r2.status_code == 200
    assert r1.headers["x-request-id"] != r2.headers["x-request-id"]
    assert await gw.spend() == 2 * micro(gw, GPT4O, 10, 1)


async def test_stream_never_started_still_settles_and_closes_upstream(gw: Gateway) -> None:
    """The client disconnects before the response starts, so Starlette never pulls from the body
    generator and its ``finally`` never runs. The response wrapper must still settle and close."""
    gw.providers["openai"].stream_scripts = [stream_script(["Hello", " world"])]
    body = json.dumps({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "stream": True})
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "server": ("gw", 80),
        "client": ("test", 1),
        "headers": [(b"authorization", f"Bearer {KEY}".encode()), (b"content-type", b"application/json")],
    }

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": body.encode(), "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        raise OSError("client went away")  # uvicorn's behaviour for a closed socket (ASGI 2.4)

    app = gw.client._transport.app  # type: ignore[attr-defined]
    with contextlib.suppress(Exception):
        await asyncio.wait_for(app(scope, receive, send), timeout=3)

    assert gw.providers["openai"].closed_streams == 1
    rec = gw.audit.records[-1]
    assert (rec.status, rec.completion_tokens) == ("client_disconnect", 0)
    est_prompt = rec.prompt_tokens
    assert est_prompt is not None
    # Billed the prompt only (the provider was already processing it), not the reserved estimate.
    assert await gw.spend() == micro(gw, GPT4O, est_prompt, 0)
    assert not await gw.redis.keys("*:resv:*") and not await gw.redis.keys("*reservation*")

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from gateway.providers.errors import (
    ClientRequestError,
    ProviderConnectionError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from gateway.providers.openai import OpenAIProvider

from .helpers import FAST, ScriptedStream, collect, collect_until_error, content_of, req, sse

BASE = "https://api.openai.test/v1"


def chunk(content: str | None = None, *, role: bool = False, finish: str | None = None) -> dict[str, object]:
    delta: dict[str, object] = {}
    if role:
        delta["role"] = "assistant"
    if content is not None:
        delta["content"] = content
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-2024-08-06",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        "usage": None,
    }


USAGE_CHUNK = {
    "id": "chatcmpl-1",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "gpt-4o-2024-08-06",
    "choices": [],
    "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
}


@pytest.fixture
async def provider() -> AsyncIterator[OpenAIProvider]:
    async with httpx.AsyncClient(base_url=BASE) as client:
        yield OpenAIProvider(client, FAST, api_key="sk-test")


@pytest.fixture
def mock() -> AsyncIterator[respx.MockRouter]:
    with respx.mock(base_url=BASE, assert_all_called=False) as router:
        yield router


async def test_complete_passthrough(provider: OpenAIProvider, mock: respx.MockRouter) -> None:
    body = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-2024-08-06",
        "system_fingerprint": "fp_1",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello", "refusal": None},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
    }
    route = mock.post("/chat/completions").respond(200, json=body)

    out = await provider.complete(
        req(stream_options={"include_usage": True}, service_tier="flex", temperature=0.2), "gpt-4o-2024-08-06"
    )

    sent = json.loads(route.calls.last.request.content)
    assert route.calls.last.request.headers["authorization"] == "Bearer sk-test"
    assert sent["model"] == "gpt-4o-2024-08-06"
    assert sent["stream"] is False
    assert "stream_options" not in sent
    assert sent["service_tier"] == "flex"  # unknown OpenAI params are forwarded
    assert out.choices[0].message.content == "hello"
    assert out.usage is not None and out.usage.total_tokens == 10
    assert out.model_dump()["system_fingerprint"] == "fp_1"  # extra fields survive


async def test_stream_forces_include_usage_and_stops_at_done(
    provider: OpenAIProvider, mock: respx.MockRouter
) -> None:
    route = mock.post("/chat/completions").respond(
        200,
        content=sse(
            chunk("", role=True),
            chunk("Hel"),
            chunk("lo"),
            chunk(finish="stop"),
            USAGE_CHUNK,
            "[DONE]",
            chunk("ignored after DONE"),
        ),
        headers={"content-type": "text/event-stream"},
    )

    chunks = await collect(
        provider.stream(req(stream=True, stream_options={"include_usage": False}), "gpt-4o")
    )

    sent = json.loads(route.calls.last.request.content)
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert content_of(chunks) == "Hello"
    assert chunks[-2].choices[0].finish_reason == "stop"
    assert chunks[-1].is_usage_only and chunks[-1].usage is not None
    assert chunks[-1].usage.prompt_tokens == 9


async def test_stream_without_done_is_truncated(provider: OpenAIProvider, mock: respx.MockRouter) -> None:
    mock.post("/chat/completions").respond(200, content=sse(chunk("", role=True), chunk("par")))
    got, err = await collect_until_error(provider.stream(req(stream=True), "gpt-4o"))
    assert content_of(got) == "par"
    assert isinstance(err, ProviderResponseError) and "[DONE]" in err.message


async def test_mid_stream_error_object(provider: OpenAIProvider, mock: respx.MockRouter) -> None:
    mock.post("/chat/completions").respond(
        200,
        content=sse(chunk("", role=True), chunk("x"), {"error": {"type": "server_error", "message": "boom"}}),
    )
    got, err = await collect_until_error(provider.stream(req(stream=True), "gpt-4o"))
    assert len(got) == 2
    assert isinstance(err, ProviderUnavailableError) and err.message == "boom"


async def test_http_400_is_client_error(provider: OpenAIProvider, mock: respx.MockRouter) -> None:
    mock.post("/chat/completions").respond(
        400, json={"error": {"message": "context too long", "code": "context_length_exceeded"}}
    )
    with pytest.raises(ClientRequestError) as info:
        await provider.complete(req(), "gpt-4o")
    assert info.value.code == "context_length_exceeded"


async def test_stream_429_raises_before_first_chunk(provider: OpenAIProvider, mock: respx.MockRouter) -> None:
    mock.post("/chat/completions").respond(
        429, json={"error": {"message": "slow down"}}, headers={"retry-after-ms": "1500"}
    )
    got, err = await collect_until_error(provider.stream(req(stream=True), "gpt-4o"))
    assert got == []
    assert isinstance(err, ProviderRateLimitError) and err.retry_after_s == 1.5


async def test_non_json_200_is_bad_response(provider: OpenAIProvider, mock: respx.MockRouter) -> None:
    mock.post("/chat/completions").respond(200, content=b"<html>oops</html>")
    with pytest.raises(ProviderResponseError):
        await provider.complete(req(), "gpt-4o")


async def test_unexpected_shape_is_bad_response(provider: OpenAIProvider, mock: respx.MockRouter) -> None:
    mock.post("/chat/completions").respond(200, json={"id": "x", "choices": "nope"})
    with pytest.raises(ProviderResponseError, match="unexpected response shape"):
        await provider.complete(req(), "gpt-4o")


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (httpx.ConnectError("refused"), ProviderConnectionError),
        (httpx.ReadTimeout("slow"), ProviderTimeoutError),
    ],
)
async def test_transport_errors(
    provider: OpenAIProvider, mock: respx.MockRouter, exc: Exception, expected: type[Exception]
) -> None:
    mock.post("/chat/completions").mock(side_effect=exc)
    with pytest.raises(expected):
        await provider.complete(req(), "gpt-4o")
    with pytest.raises(expected):
        await collect(provider.stream(req(stream=True), "gpt-4o"))


async def test_headers_never_arrive_hits_ttft_timeout(
    provider: OpenAIProvider, mock: respx.MockRouter
) -> None:
    async def hang(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200)

    mock.post("/chat/completions").mock(side_effect=hang)
    with pytest.raises(ProviderTimeoutError, match="response headers"):
        await collect(provider.stream(req(stream=True), "gpt-4o"))


async def test_stalled_stream_hits_idle_timeout(provider: OpenAIProvider, mock: respx.MockRouter) -> None:
    upstream = ScriptedStream([(0, sse(chunk("", role=True))), (2.0, sse(chunk("late")))])
    mock.post("/chat/completions").respond(200, stream=upstream)

    got, err = await collect_until_error(provider.stream(req(stream=True), "gpt-4o"))

    assert len(got) == 1
    assert isinstance(err, ProviderTimeoutError) and "idle" in err.message
    assert upstream.closed


async def test_early_close_closes_upstream(provider: OpenAIProvider, mock: respx.MockRouter) -> None:
    upstream = ScriptedStream([(0, sse(chunk("", role=True))), (0, sse(chunk("a"))), (0.2, sse(chunk("b")))])
    mock.post("/chat/completions").respond(200, stream=upstream)

    stream = provider.stream(req(stream=True), "gpt-4o")
    first = await anext(stream)
    await stream.aclose()  # client disconnected

    assert first.choices[0].delta.role == "assistant"
    assert upstream.closed

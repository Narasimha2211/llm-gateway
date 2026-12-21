from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx

from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.errors import (
    ProviderAuthError,
    ProviderResponseError,
    ProviderUnavailableError,
    UnsupportedRequestError,
)

from .helpers import FAST, anthropic_sse, collect, collect_until_error, content_of, req

BASE = "https://api.anthropic.test"
MODEL = "claude-sonnet-4-5"


@pytest.fixture
async def provider() -> AsyncIterator[AnthropicProvider]:
    async with httpx.AsyncClient(base_url=BASE) as client:
        yield AnthropicProvider(client, FAST, api_key="ak-test", default_max_tokens=512)


@pytest.fixture
def mock() -> AsyncIterator[respx.MockRouter]:
    with respx.mock(base_url=BASE, assert_all_called=False) as router:
        yield router


def payload(p: AnthropicProvider, **kwargs: Any) -> dict[str, Any]:
    return p.build_payload(req(**kwargs), MODEL, stream=False)


# --------------------------------------------------------------------------------- request translation


def test_system_and_developer_lifted_and_same_role_turns_merged(provider: AnthropicProvider) -> None:
    out = payload(
        provider,
        messages=[
            {"role": "system", "content": "Be terse."},
            {"role": "developer", "content": [{"type": "text", "text": "Use metric."}]},
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
            {"role": "assistant", "content": "c"},
            {"role": "system", "content": "Late rule."},
            {"role": "user", "content": "d"},
        ],
    )
    assert out["system"] == "Be terse.\n\nUse metric.\n\nLate rule."
    assert [m["role"] for m in out["messages"]] == ["user", "assistant", "user"]
    assert out["messages"][0]["content"] == [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]


def test_tool_calls_and_results_round_trip(provider: AnthropicProvider) -> None:
    out = payload(
        provider,
        messages=[
            {"role": "user", "content": "weather in Paris and Rome?"},
            {
                "role": "assistant",
                "content": "Checking.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city":"Rome"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "18C"},
            {"role": "tool", "tool_call_id": "call_2", "content": "24C"},
            {"role": "user", "content": "thanks"},
        ],
    )
    assistant, results = out["messages"][1], out["messages"][2]
    assert assistant["content"] == [
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "call_1", "name": "weather", "input": {"city": "Paris"}},
        {"type": "tool_use", "id": "call_2", "name": "weather", "input": {"city": "Rome"}},
    ]
    # All tool results (plus the follow-up text) land in ONE user turn, as Anthropic requires.
    assert results["role"] == "user"
    assert results["content"] == [
        {"type": "tool_result", "tool_use_id": "call_1", "content": "18C"},
        {"type": "tool_result", "tool_use_id": "call_2", "content": "24C"},
        {"type": "text", "text": "thanks"},
    ]
    assert len(out["messages"]) == 3


def test_non_json_tool_arguments_are_unsupported(provider: AnthropicProvider) -> None:
    with pytest.raises(UnsupportedRequestError, match="non-JSON"):
        payload(
            provider,
            messages=[
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{oops"}}
                    ],
                },
            ],
        )


def test_max_tokens_required_with_default_and_precedence(provider: AnthropicProvider) -> None:
    assert payload(provider)["max_tokens"] == 512
    assert payload(provider, max_tokens=100)["max_tokens"] == 100
    assert payload(provider, max_tokens=100, max_completion_tokens=200)["max_tokens"] == 200


def test_sampling_params(provider: AnthropicProvider) -> None:
    out = payload(
        provider, temperature=1.7, top_p=0.9, stop=["\n\n", "  ", "END"], user="u-1", presence_penalty=1.0
    )
    assert out["temperature"] == 1.0  # clamped to Anthropic's range
    assert "top_p" not in out  # not combined with temperature
    assert out["stop_sequences"] == ["END"]  # whitespace-only stops are rejected by Anthropic
    assert out["metadata"] == {"user_id": "u-1"}
    assert "presence_penalty" not in out
    assert payload(provider, top_p=0.5)["top_p"] == 0.5


TOOL = {"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}


@pytest.mark.parametrize(
    ("choice", "parallel", "expected"),
    [
        (None, None, None),
        ("auto", None, {"type": "auto"}),
        ("required", None, {"type": "any"}),
        ("none", None, {"type": "none"}),
        ({"type": "function", "function": {"name": "f"}}, None, {"type": "tool", "name": "f"}),
        ("required", False, {"type": "any", "disable_parallel_tool_use": True}),
        (None, False, {"type": "auto", "disable_parallel_tool_use": True}),
        ("none", False, {"type": "none"}),
    ],
)
def test_tools_and_tool_choice(
    provider: AnthropicProvider, choice: Any, parallel: bool | None, expected: dict[str, Any] | None
) -> None:
    kwargs: dict[str, Any] = {"tools": [TOOL]}
    if choice is not None:
        kwargs["tool_choice"] = choice
    if parallel is not None:
        kwargs["parallel_tool_calls"] = parallel
    out = payload(provider, **kwargs)
    assert out["tools"] == [{"name": "f", "description": "d", "input_schema": {"type": "object"}}]
    assert out.get("tool_choice") == expected


def test_tool_without_parameters_gets_empty_object_schema(provider: AnthropicProvider) -> None:
    out = payload(provider, tools=[{"type": "function", "function": {"name": "ping"}}])
    assert out["tools"] == [{"name": "ping", "input_schema": {"type": "object", "properties": {}}}]


def test_images(provider: AnthropicProvider) -> None:
    out = payload(
        provider,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "compare"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                    {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}},
                ],
            }
        ],
    )
    assert out["messages"][0]["content"][1:] == [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
        {"type": "image", "source": {"type": "url", "url": "https://example.com/cat.jpg"}},
    ]


@pytest.mark.parametrize(
    ("kwargs", "feature"),
    [
        ({"n": 2}, "n>1"),
        ({"logprobs": True}, "logprobs"),
        ({"seed": 7}, "seed"),
        ({"response_format": {"type": "json_object"}}, "response_format:json_object"),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}],
                    }
                ]
            },
            "content:input_audio@user",
        ),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "ftp://x/y.png"}}],
                    }
                ]
            },
            "image_url:unsupported_scheme",
        ),
    ],
)
def test_unsupported_features(provider: AnthropicProvider, kwargs: dict[str, Any], feature: str) -> None:
    assert feature in provider.unsupported_features(req(**kwargs))


def test_plain_request_is_supported(provider: AnthropicProvider) -> None:
    assert (
        provider.unsupported_features(req(tools=[TOOL], temperature=0.3, response_format={"type": "text"}))
        == []
    )


async def test_unsupported_request_never_hits_network(
    provider: AnthropicProvider, mock: respx.MockRouter
) -> None:
    route = mock.post("/v1/messages").respond(200, json={})
    with pytest.raises(UnsupportedRequestError):
        await provider.complete(req(n=3), MODEL)
    assert not route.called


# -------------------------------------------------------------------------------- response translation


async def test_complete_maps_text_tool_use_and_usage(
    provider: AnthropicProvider, mock: respx.MockRouter
) -> None:
    route = mock.post("/v1/messages").respond(
        200,
        json={
            "id": "msg_01",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "s"},
                {"type": "text", "text": "Let me check. "},
                {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Paris"}},
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 10,
                "cache_creation_input_tokens": 5,
                "cache_read_input_tokens": 20,
                "output_tokens": 7,
            },
        },
    )

    out = await provider.complete(req(), MODEL)

    sent = route.calls.last.request
    assert sent.headers["x-api-key"] == "ak-test"
    assert sent.headers["anthropic-version"] == "2023-06-01"
    assert json.loads(sent.content)["stream"] is False
    assert out.id == "chatcmpl-msg_01"
    msg = out.choices[0].message
    assert msg.content == "Let me check. "
    assert msg.tool_calls is not None
    assert msg.tool_calls[0].id == "toolu_1"
    assert json.loads(msg.tool_calls[0].function.arguments) == {"city": "Paris"}
    assert out.choices[0].finish_reason == "tool_calls"
    assert out.usage is not None
    assert (out.usage.prompt_tokens, out.usage.completion_tokens, out.usage.total_tokens) == (35, 7, 42)
    assert out.usage.model_dump()["prompt_tokens_details"]["cached_tokens"] == 20


@pytest.mark.parametrize(
    ("stop", "finish"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("refusal", "content_filter"),
        ("brand_new_reason", "stop"),
    ],
)
async def test_stop_reason_mapping(
    provider: AnthropicProvider, mock: respx.MockRouter, stop: str, finish: str
) -> None:
    mock.post("/v1/messages").respond(
        200,
        json={
            "id": "m",
            "model": MODEL,
            "content": [{"type": "text", "text": "x"}],
            "stop_reason": stop,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )
    assert (await provider.complete(req(), MODEL)).choices[0].finish_reason == finish


@pytest.mark.parametrize(("status", "cls"), [(529, ProviderUnavailableError), (401, ProviderAuthError)])
async def test_http_errors(
    provider: AnthropicProvider, mock: respx.MockRouter, status: int, cls: type
) -> None:
    mock.post("/v1/messages").respond(
        status, json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    )
    with pytest.raises(cls):
        await provider.complete(req(), MODEL)


# ----------------------------------------------------------------------------------------- streaming

START = {
    "type": "message_start",
    "message": {
        "id": "msg_s",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": [],
        "usage": {"input_tokens": 25, "output_tokens": 1},
    },
}


async def test_stream_text_and_tool_use(provider: AnthropicProvider, mock: respx.MockRouter) -> None:
    route = mock.post("/v1/messages").respond(
        200,
        content=anthropic_sse(
            START,
            {"type": "ping"},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}},
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "toolu_9", "name": "weather", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"ci'},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": 'ty":"Paris"}'},
            },
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 15}},
            {"type": "message_stop"},
        ),
    )

    chunks = await collect(provider.stream(req(stream=True), MODEL))

    assert json.loads(route.calls.last.request.content)["stream"] is True
    assert {c.id for c in chunks} == {"chatcmpl-msg_s"}
    assert chunks[0].choices[0].delta.role == "assistant"
    assert content_of(chunks) == "Hello"

    tool_deltas = [tc for c in chunks if c.choices for tc in (c.choices[0].delta.tool_calls or [])]
    assert tool_deltas[0].index == 0 and tool_deltas[0].id == "toolu_9"
    assert tool_deltas[0].function is not None and tool_deltas[0].function.name == "weather"
    args = "".join((tc.function.arguments or "") for tc in tool_deltas if tc.function)
    assert json.loads(args) == {"city": "Paris"}

    assert chunks[-2].choices[0].finish_reason == "tool_calls"
    final = chunks[-1]
    assert final.is_usage_only and final.usage is not None
    assert (final.usage.prompt_tokens, final.usage.completion_tokens) == (25, 15)


async def test_stream_error_event_mid_stream(provider: AnthropicProvider, mock: respx.MockRouter) -> None:
    mock.post("/v1/messages").respond(
        200,
        content=anthropic_sse(
            START,
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}},
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
        ),
    )

    got, err = await collect_until_error(provider.stream(req(stream=True), MODEL))

    assert content_of(got) == "partial"
    assert isinstance(err, ProviderUnavailableError) and err.retryable
    assert err.partial_usage is not None and err.partial_usage.prompt_tokens == 25


async def test_stream_truncated_before_message_stop(
    provider: AnthropicProvider, mock: respx.MockRouter
) -> None:
    mock.post("/v1/messages").respond(
        200,
        content=anthropic_sse(
            START,
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "cut"}},
        ),
    )
    _, err = await collect_until_error(provider.stream(req(stream=True), MODEL))
    assert isinstance(err, ProviderResponseError) and "message_stop" in err.message
    assert err.partial_usage is not None and err.partial_usage.prompt_tokens == 25


async def test_stream_event_before_message_start(provider: AnthropicProvider, mock: respx.MockRouter) -> None:
    mock.post("/v1/messages").respond(
        200,
        content=anthropic_sse(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "?"}},
        ),
    )
    _, err = await collect_until_error(provider.stream(req(stream=True), MODEL))
    assert isinstance(err, ProviderResponseError)

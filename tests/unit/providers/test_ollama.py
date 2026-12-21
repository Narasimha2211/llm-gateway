from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx

from gateway.providers.errors import (
    ClientRequestError,
    ModelNotFoundError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from gateway.providers.ollama import OllamaProvider

from .helpers import FAST, collect, collect_until_error, content_of, ndjson, req

BASE = "http://ollama.test:11434"
MODEL = "llama3.1:8b"


@pytest.fixture
async def provider() -> AsyncIterator[OllamaProvider]:
    async with httpx.AsyncClient(base_url=BASE) as client:
        yield OllamaProvider(client, FAST)


@pytest.fixture
def mock() -> AsyncIterator[respx.MockRouter]:
    with respx.mock(base_url=BASE, assert_all_called=False) as router:
        yield router


def payload(p: OllamaProvider, **kwargs: Any) -> dict[str, Any]:
    return p.build_payload(req(**kwargs), MODEL, stream=False)


def test_message_and_options_mapping(provider: OllamaProvider) -> None:
    out = payload(
        provider,
        messages=[
            {"role": "developer", "content": "be brief"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}},
                ],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"q":"cat"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "a cat"},
        ],
        max_tokens=64,
        temperature=0.4,
        top_p=0.9,
        seed=3,
        stop="END",
        frequency_penalty=0.5,
    )
    msgs = out["messages"]
    assert msgs[0] == {"role": "system", "content": "be brief"}
    assert msgs[1] == {"role": "user", "content": "what is this?", "images": ["/9j/4AAQ"]}
    assert msgs[2]["tool_calls"] == [{"function": {"name": "lookup", "arguments": {"q": "cat"}}}]
    assert msgs[3] == {"role": "tool", "content": "a cat", "tool_name": "lookup"}
    assert out["options"] == {
        "num_predict": 64,
        "temperature": 0.4,
        "top_p": 0.9,
        "seed": 3,
        "frequency_penalty": 0.5,
        "stop": ["END"],
    }
    assert out["stream"] is False


def test_no_options_key_when_nothing_set(provider: OllamaProvider) -> None:
    assert "options" not in payload(provider)


TOOL = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}


def test_tools_and_tool_choice_none(provider: OllamaProvider) -> None:
    assert payload(provider, tools=[TOOL])["tools"] == [TOOL]
    assert "tools" not in payload(provider, tools=[TOOL], tool_choice="none")


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [
        ({"type": "json_object"}, "json"),
        (
            {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}},
            {"type": "object"},
        ),
        ({"type": "text"}, None),
    ],
)
def test_response_format(provider: OllamaProvider, fmt: dict[str, Any], expected: Any) -> None:
    assert payload(provider, response_format=fmt).get("format") == expected


@pytest.mark.parametrize(
    ("kwargs", "feature"),
    [
        ({"n": 2}, "n>1"),
        ({"logprobs": True}, "logprobs"),
        ({"tools": [TOOL], "tool_choice": "required"}, "tool_choice:forced"),
        (
            {"tools": [TOOL], "tool_choice": {"type": "function", "function": {"name": "f"}}},
            "tool_choice:forced",
        ),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "https://x/cat.png"}}],
                    }
                ]
            },
            "image_url:remote",
        ),
    ],
)
def test_unsupported_features(provider: OllamaProvider, kwargs: dict[str, Any], feature: str) -> None:
    assert feature in provider.unsupported_features(req(**kwargs))


async def test_complete_with_tool_calls(provider: OllamaProvider, mock: respx.MockRouter) -> None:
    route = mock.post("/api/chat").respond(
        200,
        json={
            "model": MODEL,
            "created_at": "2026-12-21T00:00:00Z",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "lookup", "arguments": {"q": "cat"}}}],
            },
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 30,
            "eval_count": 12,
        },
    )

    out = await provider.complete(req(tools=[TOOL]), MODEL)

    assert json.loads(route.calls.last.request.content)["model"] == MODEL
    msg = out.choices[0].message
    assert msg.content is None
    assert msg.tool_calls is not None and msg.tool_calls[0].id.startswith("call_")
    assert json.loads(msg.tool_calls[0].function.arguments) == {"q": "cat"}
    assert out.choices[0].finish_reason == "tool_calls"
    assert out.usage is not None and (out.usage.prompt_tokens, out.usage.completion_tokens) == (30, 12)


async def test_complete_length_finish(provider: OllamaProvider, mock: respx.MockRouter) -> None:
    mock.post("/api/chat").respond(
        200,
        json={
            "model": MODEL,
            "message": {"role": "assistant", "content": "abc"},
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": 1,
            "eval_count": 3,
        },
    )
    out = await provider.complete(req(), MODEL)
    assert out.choices[0].finish_reason == "length"
    assert out.choices[0].message.content == "abc"


async def test_stream_ndjson(provider: OllamaProvider, mock: respx.MockRouter) -> None:
    mock.post("/api/chat").respond(
        200,
        content=ndjson(
            {"model": MODEL, "message": {"role": "assistant", "content": "Hel"}, "done": False},
            {"model": MODEL, "message": {"role": "assistant", "content": "lo"}, "done": False},
            {
                "model": MODEL,
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 8,
                "eval_count": 2,
            },
        ),
        headers={"content-type": "application/x-ndjson"},
    )

    chunks = await collect(provider.stream(req(stream=True), MODEL))

    assert chunks[0].choices[0].delta.role == "assistant"
    assert content_of(chunks) == "Hello"
    assert len({c.id for c in chunks}) == 1
    assert chunks[-2].choices[0].finish_reason == "stop"
    assert chunks[-1].is_usage_only and chunks[-1].usage is not None
    assert chunks[-1].usage.total_tokens == 10


async def test_stream_tool_calls(provider: OllamaProvider, mock: respx.MockRouter) -> None:
    mock.post("/api/chat").respond(
        200,
        content=ndjson(
            {
                "model": MODEL,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "a", "arguments": {"x": 1}}},
                        {"function": {"name": "b", "arguments": {}}},
                    ],
                },
                "done": False,
            },
            {
                "model": MODEL,
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 9,
            },
        ),
    )

    chunks = await collect(provider.stream(req(stream=True, tools=[TOOL]), MODEL))

    calls = [tc for c in chunks if c.choices for tc in (c.choices[0].delta.tool_calls or [])]
    assert [c.index for c in calls] == [0, 1]
    assert calls[0].function is not None and json.loads(calls[0].function.arguments or "") == {"x": 1}
    assert chunks[-2].choices[0].finish_reason == "tool_calls"


async def test_stream_error_line(provider: OllamaProvider, mock: respx.MockRouter) -> None:
    mock.post("/api/chat").respond(
        200,
        content=ndjson(
            {"model": MODEL, "message": {"role": "assistant", "content": "a"}, "done": False},
            {"error": "llama runner process has terminated"},
        ),
    )
    got, err = await collect_until_error(provider.stream(req(stream=True), MODEL))
    assert content_of(got) == "a"
    assert isinstance(err, ProviderUnavailableError)


async def test_stream_missing_done(provider: OllamaProvider, mock: respx.MockRouter) -> None:
    mock.post("/api/chat").respond(
        200, content=ndjson({"model": MODEL, "message": {"role": "assistant", "content": "a"}, "done": False})
    )
    _, err = await collect_until_error(provider.stream(req(stream=True), MODEL))
    assert isinstance(err, ProviderResponseError)


async def test_stream_invalid_json_line(provider: OllamaProvider, mock: respx.MockRouter) -> None:
    mock.post("/api/chat").respond(200, content=b'{"model": "m", "done": false}\n{broken\n')
    _, err = await collect_until_error(provider.stream(req(stream=True), MODEL))
    assert isinstance(err, ProviderResponseError)


@pytest.mark.parametrize(("status", "cls"), [(404, ModelNotFoundError), (400, ClientRequestError)])
async def test_http_errors(provider: OllamaProvider, mock: respx.MockRouter, status: int, cls: type) -> None:
    mock.post("/api/chat").respond(status, json={"error": f"model '{MODEL}' not found"})
    with pytest.raises(cls, match="not found"):
        await provider.complete(req(), MODEL)

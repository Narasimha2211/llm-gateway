"""Helpers to fake provider wire formats and misbehaving upstreams."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from gateway.providers.base import ProviderTimeouts
from gateway.schemas.openai import ChatCompletionChunk, ChatCompletionRequest

FAST = ProviderTimeouts(connect_s=1, ttft_s=0.5, idle_s=0.5, total_s=2)


def req(**kwargs: Any) -> ChatCompletionRequest:
    kwargs.setdefault("model", "gpt-4o")
    kwargs.setdefault("messages", [{"role": "user", "content": "hi"}])
    return ChatCompletionRequest.model_validate(kwargs)


def sse(*events: dict[str, Any] | str | tuple[str, dict[str, Any]]) -> bytes:
    """``dict`` → ``data: <json>``; ``str`` → raw data; ``(name, dict)`` → named event."""
    out: list[str] = []
    for ev in events:
        if isinstance(ev, tuple):
            name, payload = ev
            out.append(f"event: {name}\ndata: {json.dumps(payload)}\n\n")
        elif isinstance(ev, dict):
            out.append(f"data: {json.dumps(ev)}\n\n")
        else:
            out.append(f"data: {ev}\n\n")
    return "".join(out).encode()


def anthropic_sse(*events: dict[str, Any]) -> bytes:
    return sse(*((ev["type"], ev) for ev in events))


def ndjson(*objs: dict[str, Any]) -> bytes:
    return "".join(json.dumps(o) + "\n" for o in objs).encode()


class ScriptedStream(httpx.AsyncByteStream):
    """Yields byte chunks after scripted delays and records whether the consumer closed it."""

    def __init__(self, parts: Sequence[tuple[float, bytes]]) -> None:
        self.parts = parts
        self.closed = False
        self.sent = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for delay, data in self.parts:
            if delay:
                await asyncio.sleep(delay)
            self.sent += 1
            yield data

    async def aclose(self) -> None:
        self.closed = True


async def collect(stream: AsyncIterator[ChatCompletionChunk]) -> list[ChatCompletionChunk]:
    return [c async for c in stream]


async def collect_until_error(
    stream: AsyncIterator[ChatCompletionChunk],
) -> tuple[list[ChatCompletionChunk], BaseException]:
    got: list[ChatCompletionChunk] = []
    try:
        async for c in stream:
            got.append(c)
    except Exception as exc:
        return got, exc
    raise AssertionError(f"stream completed without error after {len(got)} chunks")


def content_of(chunks: list[ChatCompletionChunk]) -> str:
    return "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)

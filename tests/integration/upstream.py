"""Fake OpenAI / Anthropic / Ollama upstreams behind an ``httpx.MockTransport``.

The gateway's real provider adapters talk to it over httpx, so requests and responses (JSON, SSE and
streams that die mid-body) cross the real wire-format code paths.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

HOSTS = {"openai.mock": "openai", "anthropic.mock": "anthropic", "ollama.mock": "ollama"}
WORDS = ["Hello", " from", " the", " upstream"]


class _Body(httpx.AsyncByteStream):
    def __init__(self, parts: list[bytes], crash_after: int | None = None, gap_s: float = 0.0) -> None:
        self.parts = parts
        self.crash_after = crash_after
        self.gap_s = gap_s

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for i, part in enumerate(self.parts):
            if self.crash_after is not None and i == self.crash_after:
                raise httpx.ReadError("connection reset by peer")
            if self.gap_s:
                await asyncio.sleep(self.gap_s)
            yield part


def _sse(events: list[str]) -> list[bytes]:
    return [e.encode() for e in events]


@dataclass
class Upstream:
    """``mode[provider]``: ok | 503 | 429 | 400 | crash (stream dies after 2 content chunks) | down."""

    mode: dict[str, str] = field(
        default_factory=lambda: {"openai": "ok", "anthropic": "ok", "ollama": "down"}
    )
    calls: Counter[str] = field(default_factory=Counter)
    delay_s: float = 0.0
    prompt_tokens: int = 20
    completion_tokens: int = 4

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        provider = HOSTS[request.url.host]
        self.calls[provider] += 1
        mode = self.mode[provider]
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if mode == "down":
            raise httpx.ConnectError("connection refused", request=request)
        if mode in ("503", "429", "400"):
            return self._error(provider, int(mode))
        body = json.loads(request.content)
        stream = bool(body.get("stream"))
        crash = mode == "crash"
        if provider == "openai":
            return self._openai(body, stream, crash)
        return self._anthropic(body, stream, crash)

    # ----------------------------------------------------------------------------------- errors
    @staticmethod
    def _error(provider: str, status: int) -> httpx.Response:
        if status == 400:
            err: dict[str, Any] = {
                "message": "This model's maximum context length is 128000 tokens.",
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
            }
        else:
            err = {"message": "upstream overloaded", "type": "server_error"}
        if provider == "anthropic":
            kind = "invalid_request_error" if status == 400 else "overloaded_error"
            return httpx.Response(
                status, json={"type": "error", "error": {"type": kind, "message": err["message"]}}
            )
        return httpx.Response(status, json={"error": err})

    # ----------------------------------------------------------------------------------- openai
    def _openai(self, body: dict[str, Any], stream: bool, crash: bool) -> httpx.Response:
        base = {"id": "chatcmpl-up", "created": 1, "model": body["model"]}
        usage = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }
        if not stream:
            return httpx.Response(
                200,
                json=base
                | {
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(WORDS)},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                },
            )
        c = base | {"object": "chat.completion.chunk"}

        def ev(choices: list[dict[str, Any]], **extra: Any) -> str:
            return f"data: {json.dumps(c | {'choices': choices} | extra)}\n\n"

        events = [ev([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])]
        events += [ev([{"index": 0, "delta": {"content": w}, "finish_reason": None}]) for w in WORDS]
        events += [
            ev([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
            ev([], usage=usage),
            "data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_Body(_sse(events), crash_after=3 if crash else None),
        )

    # -------------------------------------------------------------------------------- anthropic
    def _anthropic(self, body: dict[str, Any], stream: bool, crash: bool) -> httpx.Response:
        if not stream:
            return httpx.Response(
                200,
                json={
                    "id": "msg_up",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": [{"type": "text", "text": "".join(WORDS)}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": self.prompt_tokens, "output_tokens": self.completion_tokens},
                },
            )

        def ev(payload: dict[str, Any]) -> str:
            return f"event: {payload['type']}\ndata: {json.dumps(payload)}\n\n"

        events = [
            ev(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_up",
                        "type": "message",
                        "role": "assistant",
                        "model": body["model"],
                        "content": [],
                        "usage": {"input_tokens": self.prompt_tokens, "output_tokens": 1},
                    },
                }
            )
        ]
        events.append(
            ev({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        )
        events += [
            ev({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": w}})
            for w in WORDS
        ]
        events += [
            ev({"type": "content_block_stop", "index": 0}),
            ev(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": self.completion_tokens},
                }
            ),
            ev({"type": "message_stop"}),
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_Body(_sse(events), crash_after=4 if crash else None),
        )

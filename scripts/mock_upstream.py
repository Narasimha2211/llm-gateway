"""Mock OpenAI + Anthropic upstream for local benchmarks (no API keys, no cost).

    uvicorn --app-dir scripts mock_upstream:app --port 18081 --no-access-log

Point the gateway at it:
    GW_OPENAI_BASE_URL=http://127.0.0.1:18081/v1   GW_OPENAI_API_KEY=mock
    GW_ANTHROPIC_BASE_URL=http://127.0.0.1:18081   GW_ANTHROPIC_API_KEY=mock

Behaviour is adjustable at runtime (e.g. to simulate an outage mid-benchmark):
    curl -X POST localhost:18081/_control -d '{"openai": "503", "latency_ms": 20}'
Modes per provider: ok | 503 | 429. ``latency_ms`` is the delay before the first byte; streamed
chunks are spaced ``chunk_gap_ms`` apart.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

WORDS = [" The", " quick", " brown", " fox", " jumps", " over", " the", " lazy", " dog", "."] * 2
PROMPT_TOKENS = 24

state: dict[str, Any] = {"openai": "ok", "anthropic": "ok", "latency_ms": 20, "chunk_gap_ms": 2}
calls: Counter[str] = Counter()
app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False})


@app.post("/_control")
async def control(request: Request) -> dict[str, Any]:
    state.update(await request.json())
    return state


@app.get("/_stats")
async def stats() -> dict[str, Any]:
    return {"state": state, "calls": dict(calls)}


async def _gate(provider: str) -> Response | None:
    calls[provider] += 1
    await asyncio.sleep(state["latency_ms"] / 1000)
    mode = state[provider]
    if mode == "ok":
        return None
    status = int(mode)
    if provider == "anthropic":
        return JSONResponse(
            {"type": "error", "error": {"type": "overloaded_error", "message": "mock"}}, status
        )
    return JSONResponse({"error": {"message": "mock upstream unavailable", "type": "server_error"}}, status)


async def _gap() -> None:
    if state["chunk_gap_ms"]:
        await asyncio.sleep(state["chunk_gap_ms"] / 1000)


@app.post("/v1/chat/completions")
async def openai(request: Request) -> Response:
    body = await request.json()
    if (err := await _gate("openai")) is not None:
        return err
    base = {"id": "chatcmpl-mock", "created": int(time.time()), "model": body["model"]}
    usage = {
        "prompt_tokens": PROMPT_TOKENS,
        "completion_tokens": len(WORDS),
        "total_tokens": PROMPT_TOKENS + len(WORDS),
    }
    if not body.get("stream"):
        return JSONResponse(
            base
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
            }
        )

    async def events() -> AsyncIterator[str]:
        c = base | {"object": "chat.completion.chunk"}
        first = c | {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}
        yield f"data: {json.dumps(first)}\n\n"
        for w in WORDS:
            await _gap()
            yield f"data: {json.dumps(c | {'choices': [{'index': 0, 'delta': {'content': w}}]})}\n\n"
        yield f"data: {json.dumps(c | {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
        yield f"data: {json.dumps(c | {'choices': [], 'usage': usage})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/v1/messages")
async def anthropic(request: Request) -> Response:
    body = await request.json()
    if (err := await _gate("anthropic")) is not None:
        return err
    if not body.get("stream"):
        return JSONResponse(
            {
                "id": "msg_mock",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": "".join(WORDS)}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": PROMPT_TOKENS, "output_tokens": len(WORDS)},
            }
        )

    def ev(payload: dict[str, Any]) -> str:
        return f"event: {payload['type']}\ndata: {json.dumps(payload)}\n\n"

    async def events() -> AsyncIterator[str]:
        yield ev(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_mock",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": [],
                    "usage": {"input_tokens": PROMPT_TOKENS, "output_tokens": 1},
                },
            }
        )
        yield ev({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        for w in WORDS:
            await _gap()
            yield ev({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": w}})
        yield ev({"type": "content_block_stop", "index": 0})
        yield ev(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": len(WORDS)},
            }
        )
        yield ev({"type": "message_stop"})

    return StreamingResponse(events(), media_type="text/event-stream")

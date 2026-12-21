"""SSE serialization and keep-alive pings."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

import anyio

from gateway.schemas.openai import ChatCompletionChunk

DONE = "data: [DONE]\n\n"
PING = ": ping\n\n"


def chunk_dict(chunk: ChatCompletionChunk) -> dict[str, Any]:
    """OpenAI's shape: absent optional fields are omitted, but ``finish_reason`` is always present."""
    data = chunk.model_dump(mode="json", exclude_none=True)
    for choice in data.get("choices", []):
        choice.setdefault("finish_reason", None)
    return data


def sse_data(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}\n\n"


_END = object()


async def with_keepalive[T](items: AsyncIterator[T], interval_s: float) -> AsyncIterator[T | None]:
    """Re-yield ``items``, yielding ``None`` whenever ``interval_s`` passes with nothing to send.

    The pending read lives in its own task, so a ping never cancels the upstream read. That task is
    cancelled and awaited on exit, so a client disconnect stops the upstream read promptly."""

    async def next_item() -> object:
        try:
            return await anext(items)
        except StopAsyncIteration:
            return _END

    pending: asyncio.Task[object] | None = None
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(next_item())
            done, _ = await asyncio.wait({pending}, timeout=interval_s)
            if not done:
                yield None
                continue
            task, pending = pending, None
            item = task.result()  # re-raises provider errors
            if item is _END:
                return
            yield item  # type: ignore[misc]
    finally:
        if pending is not None:
            pending.cancel()
            # Shielded: under a cancelled anyio scope an unshielded await returns at once, and the caller's
            # next step (closing the source) would race the still-running read task.
            with anyio.CancelScope(shield=True):
                await asyncio.wait({pending})
            if not pending.cancelled():
                with contextlib.suppress(BaseException):
                    pending.result()

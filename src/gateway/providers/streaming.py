"""Wire-format parsers (SSE, NDJSON) and the TTFT / idle timeout wrapper."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from gateway.providers.errors import ProviderResponseError, ProviderTimeoutError


@dataclass(frozen=True, slots=True)
class SSEEvent:
    event: str | None
    data: str


async def iter_sse(lines: AsyncIterator[str]) -> AsyncIterator[SSEEvent]:
    """Server-Sent Events framing (WHATWG): ``field: value`` lines, events end at a blank line,
    ``:`` lines are comments, and multiple ``data:`` lines are joined with ``\\n``."""
    event: str | None = None
    data: list[str] = []
    async for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data:
                yield SSEEvent(event, "\n".join(data))
            event, data = None, []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
        # "id" and "retry" are irrelevant for a one-shot proxied stream.
    if data:  # tolerate a missing trailing blank line
        yield SSEEvent(event, "\n".join(data))


async def iter_ndjson(provider: str, lines: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    async for line in lines:
        if not line.strip():
            continue
        yield load_json_object(provider, line)


def load_json_object(provider: str, raw: str) -> dict[str, Any]:
    try:
        obj = json.loads(raw)
    except ValueError as exc:
        raise ProviderResponseError(provider, f"invalid JSON in stream: {raw[:200]!r}") from exc
    if not isinstance(obj, dict):
        raise ProviderResponseError(provider, f"expected a JSON object in stream, got {type(obj).__name__}")
    return obj


async def with_timeouts[T](
    provider: str, items: AsyncIterator[T], *, first_s: float, idle_s: float
) -> AsyncIterator[T]:
    """Re-yield ``items``. Raise ``ProviderTimeoutError`` if the first item takes longer than ``first_s``
    (time to first token) or any later gap exceeds ``idle_s``, so a hung stream can't hold the connection."""
    budget, phase = first_s, "first token"
    try:
        while True:
            try:
                async with asyncio.timeout(budget):
                    item = await anext(items)
            except StopAsyncIteration:
                return
            except TimeoutError as exc:
                raise ProviderTimeoutError(provider, f"no stream data within {budget:g}s ({phase})") from exc
            yield item
            budget, phase = idle_s, "idle"
    finally:
        aclose = getattr(items, "aclose", None)
        if aclose is not None:
            await aclose()

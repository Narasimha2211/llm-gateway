from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from gateway.providers.errors import ProviderResponseError, ProviderTimeoutError
from gateway.providers.streaming import SSEEvent, iter_ndjson, iter_sse, with_timeouts


async def _lines(*lines: str) -> AsyncIterator[str]:
    for line in lines:
        yield line


async def _sse(*lines: str) -> list[SSEEvent]:
    return [e async for e in iter_sse(_lines(*lines))]


async def test_sse_basic_and_named_events() -> None:
    events = await _sse('data: {"a":1}', "", "event: ping", "data: {}", "")
    assert events == [SSEEvent(None, '{"a":1}'), SSEEvent("ping", "{}")]


async def test_sse_multiline_data_comments_crlf_and_no_space() -> None:
    events = await _sse(": keep-alive", "data:line1\r", "data: line2", "\r", "")
    assert events == [SSEEvent(None, "line1\nline2")]


async def test_sse_flushes_final_event_without_trailing_blank_line() -> None:
    assert await _sse("data: [DONE]") == [SSEEvent(None, "[DONE]")]


async def test_sse_event_without_data_is_not_dispatched() -> None:
    assert await _sse("event: x", "", "") == []


async def test_ndjson_rejects_invalid_json() -> None:
    with pytest.raises(ProviderResponseError, match="invalid JSON"):
        [o async for o in iter_ndjson("ollama", _lines('{"ok": true}', "{not json"))]


async def test_ndjson_rejects_non_objects() -> None:
    with pytest.raises(ProviderResponseError, match="JSON object"):
        [o async for o in iter_ndjson("ollama", _lines("[1, 2]"))]


class _Gen:
    """Async iterator with scripted delays that records aclose()."""

    def __init__(self, delays: list[float]) -> None:
        self.delays = delays
        self.closed = False

    def __aiter__(self) -> _Gen:
        return self

    async def __anext__(self) -> int:
        if not self.delays:
            raise StopAsyncIteration
        await asyncio.sleep(self.delays.pop(0))
        return 1

    async def aclose(self) -> None:
        self.closed = True


async def test_first_token_timeout() -> None:
    gen = _Gen([0.2])
    with pytest.raises(ProviderTimeoutError, match="first token"):
        [x async for x in with_timeouts("p", gen, first_s=0.05, idle_s=1)]
    assert gen.closed


async def test_idle_timeout_after_first_item() -> None:
    gen = _Gen([0.0, 0.0, 0.2])
    got: list[int] = []
    with pytest.raises(ProviderTimeoutError, match="idle"):
        async for x in with_timeouts("p", gen, first_s=1, idle_s=0.05):
            got.append(x)
    assert got == [1, 1]


async def test_slow_first_token_within_budget_then_fast_stream_ok() -> None:
    gen = _Gen([0.1, 0.0, 0.0])
    assert len([x async for x in with_timeouts("p", gen, first_s=0.5, idle_s=0.05)]) == 3
    assert gen.closed

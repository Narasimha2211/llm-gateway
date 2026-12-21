"""Provider base class: HTTP lifecycle, timeouts and error mapping shared by every adapter.

Subclasses implement only translation: ``build_payload``, ``parse_response``, ``parse_stream`` and
``unsupported_features``.

Stream contract (what the router relies on):
  * ``stream()`` yields canonical ``ChatCompletionChunk``s: first a role chunk, then content / tool-call
    deltas, then a chunk with ``finish_reason``, then **exactly one** usage-only chunk (``choices=[]``).
    The provider is always asked for usage; the gateway decides whether to forward that chunk.
  * Any failure raises a ``ProviderError``, never a raw httpx or JSON error. If it fails before the first
    chunk is yielded, falling back is invisible to the client.
  * Closing the generator early (client disconnect) closes the upstream connection right away.
"""

from __future__ import annotations

import abc
import asyncio
import itertools
import json
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

import httpx

from gateway.providers.errors import (
    ProviderError,
    ProviderResponseError,
    ProviderTimeoutError,
    UnsupportedRequestError,
    classify_http_error,
    from_transport_error,
)
from gateway.providers.streaming import with_timeouts
from gateway.schemas.openai import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChoiceDelta,
    ChunkChoice,
    ToolCallDelta,
    Usage,
)

ERROR_BODY_LIMIT = 64 * 1024


@dataclass(frozen=True, slots=True)
class ProviderTimeouts:
    connect_s: float = 5.0
    ttft_s: float = 30.0  # response headers + first stream event
    idle_s: float = 60.0  # max gap between stream events
    total_s: float = 120.0  # whole non-streaming call

    def non_stream(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.connect_s, read=self.total_s, write=self.total_s, pool=self.connect_s
        )

    def stream(self) -> httpx.Timeout:
        # Reads are bounded by with_timeouts() (TTFT, then idle), not by one fixed httpx read timeout.
        return httpx.Timeout(connect=self.connect_s, read=None, write=self.connect_s, pool=self.connect_s)


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


def new_tool_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


def dumps_compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


class ChunkFactory:
    """Builds chunks that share one id / created / model, as OpenAI's do within a stream."""

    def __init__(self, completion_id: str, model: str) -> None:
        self.id = completion_id
        self.model = model
        self.created = int(time.time())

    def delta(
        self,
        *,
        role: bool = False,
        content: str | None = None,
        tool_calls: list[ToolCallDelta] | None = None,
        finish_reason: str | None = None,
    ) -> ChatCompletionChunk:
        delta = ChoiceDelta(role="assistant" if role else None, content=content, tool_calls=tool_calls)
        return ChatCompletionChunk(
            id=self.id,
            created=self.created,
            model=self.model,
            choices=[ChunkChoice(index=0, delta=delta, finish_reason=finish_reason)],
        )

    def usage(self, usage: Usage) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id=self.id, created=self.created, model=self.model, choices=[], usage=usage
        )


class ChatProvider(Protocol):
    """What the router needs from a provider (``Provider`` satisfies it; tests use fakes)."""

    @property
    def name(self) -> str: ...

    def unsupported_features(self, req: ChatCompletionRequest) -> list[str]: ...

    async def complete(self, req: ChatCompletionRequest, model: str) -> ChatCompletion: ...

    def stream(self, req: ChatCompletionRequest, model: str) -> AsyncIterator[ChatCompletionChunk]: ...


ClientPool = httpx.AsyncClient | Sequence[httpx.AsyncClient]


class Provider(abc.ABC):
    """``client`` may be several pooled clients used round-robin. One httpx connection pool degrades
    sharply past a few dozen concurrent requests in one event loop (lock contention inside httpcore);
    spreading the same connections over a few pools keeps latency flat. See README benchmarks."""

    name: ClassVar[str]

    def __init__(self, client: ClientPool, timeouts: ProviderTimeouts) -> None:
        self._clients = [client] if isinstance(client, httpx.AsyncClient) else list(client)
        if not self._clients:
            raise ValueError("at least one client is required")
        self._next = itertools.cycle(self._clients)
        self.timeouts = timeouts

    def _pick(self) -> httpx.AsyncClient:
        return next(self._next)

    # ---------------------------------------------------------------- translation hooks (subclasses)
    @property
    @abc.abstractmethod
    def endpoint(self) -> str: ...

    def headers(self) -> dict[str, str]:
        return {}

    def unsupported_features(self, req: ChatCompletionRequest) -> list[str]:
        """Features in ``req`` this provider can't honour. The router skips providers with any."""
        return []

    @abc.abstractmethod
    def build_payload(self, req: ChatCompletionRequest, model: str, *, stream: bool) -> dict[str, Any]: ...

    @abc.abstractmethod
    def parse_response(self, data: dict[str, Any], model: str) -> ChatCompletion: ...

    @abc.abstractmethod
    def parse_stream(self, resp: httpx.Response, model: str) -> AsyncIterator[ChatCompletionChunk]: ...

    # ---------------------------------------------------------------------------------- public API
    async def complete(self, req: ChatCompletionRequest, model: str) -> ChatCompletion:
        payload = self._prepare(req, model, stream=False)
        try:
            resp = await self._pick().post(
                self.endpoint, json=payload, headers=self.headers(), timeout=self.timeouts.non_stream()
            )
        except httpx.TransportError as exc:
            raise from_transport_error(self.name, exc) from exc
        if resp.status_code >= 400:
            raise classify_http_error(
                self.name, resp.status_code, resp.content[:ERROR_BODY_LIMIT], resp.headers
            )
        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderResponseError(self.name, "response body is not JSON") from exc
        if not isinstance(data, dict):
            raise ProviderResponseError(self.name, "response body is not a JSON object")
        try:
            return self.parse_response(data, model)
        except ProviderError:
            raise
        except (KeyError, TypeError, ValueError) as exc:  # includes pydantic.ValidationError
            raise ProviderResponseError(self.name, f"unexpected response shape: {exc}") from exc

    async def stream(self, req: ChatCompletionRequest, model: str) -> AsyncIterator[ChatCompletionChunk]:
        payload = self._prepare(req, model, stream=True)
        client = self._pick()
        request = client.build_request(
            "POST", self.endpoint, json=payload, headers=self.headers(), timeout=self.timeouts.stream()
        )
        resp = await self._open_stream(client, request)
        try:
            if resp.status_code >= 400:
                body = await resp.aread()
                raise classify_http_error(self.name, resp.status_code, body[:ERROR_BODY_LIMIT], resp.headers)
            chunks = with_timeouts(
                self.name,
                self.parse_stream(resp, model),
                first_s=self.timeouts.ttft_s,
                idle_s=self.timeouts.idle_s,
            )
            async for chunk in chunks:
                yield chunk
        except httpx.TransportError as exc:
            raise from_transport_error(self.name, exc) from exc
        except ProviderError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderResponseError(self.name, f"unexpected stream shape: {exc}") from exc
        finally:
            await resp.aclose()

    # ------------------------------------------------------------------------------------- helpers
    def _prepare(self, req: ChatCompletionRequest, model: str, *, stream: bool) -> dict[str, Any]:
        unsupported = self.unsupported_features(req)
        if unsupported:
            raise UnsupportedRequestError(self.name, f"unsupported features: {', '.join(unsupported)}")
        return self.build_payload(req, model, stream=stream)

    async def _open_stream(self, client: httpx.AsyncClient, request: httpx.Request) -> httpx.Response:
        """Send and wait for response headers, bounded by the TTFT budget."""
        try:
            async with asyncio.timeout(self.timeouts.ttft_s):
                return await client.send(request, stream=True)
        except TimeoutError as exc:
            raise ProviderTimeoutError(
                self.name, f"no response headers within {self.timeouts.ttft_s:g}s"
            ) from exc
        except httpx.TransportError as exc:
            raise from_transport_error(self.name, exc) from exc

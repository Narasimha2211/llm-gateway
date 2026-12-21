"""OpenAI adapter: the canonical schema *is* OpenAI's, so this is mostly passthrough.

Differences from a dumb proxy:
  * ``stream_options.include_usage`` is always forced on, because the gateway must bill streamed tokens.
  * A stream must end with ``data: [DONE]``; anything else is a truncated stream.
  * ``{"error": ...}`` objects inside a 200 stream are classified like HTTP errors.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, ClassVar

import httpx

from gateway.providers.base import ClientPool, Provider, ProviderTimeouts
from gateway.providers.errors import ProviderResponseError, classify_stream_error
from gateway.providers.streaming import iter_sse, load_json_object
from gateway.schemas.openai import ChatCompletion, ChatCompletionChunk, ChatCompletionRequest


class OpenAIProvider(Provider):
    name: ClassVar[str] = "openai"

    def __init__(self, client: ClientPool, timeouts: ProviderTimeouts, *, api_key: str) -> None:
        super().__init__(client, timeouts)
        self._api_key = api_key

    @property
    def endpoint(self) -> str:
        return "/chat/completions"

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def build_payload(self, req: ChatCompletionRequest, model: str, *, stream: bool) -> dict[str, Any]:
        payload = req.model_dump(exclude_none=True)
        payload["model"] = model
        payload["stream"] = stream
        if stream:
            payload["stream_options"] = {**payload.get("stream_options", {}), "include_usage": True}
        else:
            payload.pop("stream_options", None)
        return payload

    def parse_response(self, data: dict[str, Any], model: str) -> ChatCompletion:
        if "error" in data:
            raise classify_stream_error(self.name, data["error"])
        return ChatCompletion.model_validate(data)

    async def parse_stream(self, resp: httpx.Response, model: str) -> AsyncIterator[ChatCompletionChunk]:
        async for event in iter_sse(resp.aiter_lines()):
            if event.data.strip() == "[DONE]":
                return
            obj = load_json_object(self.name, event.data)
            if "error" in obj:
                raise classify_stream_error(self.name, obj["error"])
            yield ChatCompletionChunk.model_validate(obj)
        raise ProviderResponseError(self.name, "stream ended without [DONE]")

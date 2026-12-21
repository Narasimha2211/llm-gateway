"""Anthropic Messages API adapter (``POST /v1/messages``).

Request translation (OpenAI → Anthropic):
  * ``system`` / ``developer`` messages are lifted into the top-level ``system`` field, joined with blank
    lines. Anthropic has no mid-conversation system turns, so their position is lost.
  * Assistant ``tool_calls`` become ``tool_use`` blocks. ``tool`` messages become ``tool_result`` blocks in a
    *user* turn. Consecutive same-role turns are merged, because Anthropic requires alternating roles and
    all tool results for one assistant turn in the next user turn.
  * ``max_tokens`` is required: falls back to the configured default.
  * ``temperature`` is clamped to Anthropic's 0..1 range. If both ``temperature`` and ``top_p`` are set,
    only ``temperature`` is sent, since recent Claude models reject the combination.
  * ``tool_choice``: auto→auto, required→any, {function}→tool, none→none.
    ``parallel_tool_calls=false`` → ``disable_parallel_tool_use``.
  * Images: data URLs become base64 sources; http(s) URLs become URL sources.
  * presence/frequency penalties have no equivalent and are dropped (sampling hints only). ``n>1``,
    ``logprobs``, ``seed`` and JSON ``response_format`` are reported as unsupported, so the router
    falls back instead of silently changing behaviour.

Response translation: text blocks are concatenated, ``tool_use`` becomes ``tool_calls`` with JSON-string
arguments, stop_reason maps to finish_reason, and prompt_tokens = input + cache-creation + cache-read tokens.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any, ClassVar

import httpx

from gateway.providers.base import (
    ChunkFactory,
    ClientPool,
    Provider,
    ProviderTimeouts,
    dumps_compact,
)
from gateway.providers.errors import (
    ProviderResponseError,
    UnsupportedRequestError,
    classify_stream_error,
)
from gateway.providers.streaming import iter_sse, load_json_object
from gateway.schemas.openai import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatMessage,
    Choice,
    FunctionCall,
    ImageUrlPart,
    NamedToolChoice,
    ResponseMessage,
    TextPart,
    ToolCall,
    ToolCallDelta,
    ToolCallFunctionDelta,
    Usage,
)

STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}

_DATA_URL = re.compile(r"^data:(?P<mime>image/[\w.+-]+);base64,(?P<data>.+)$", re.DOTALL)


def map_stop_reason(reason: str | None) -> str | None:
    if reason is None:
        return None
    return STOP_REASONS.get(reason, "stop")


def usage_from_anthropic(u: dict[str, Any]) -> Usage:
    cache_read = int(u.get("cache_read_input_tokens") or 0)
    cache_write = int(u.get("cache_creation_input_tokens") or 0)
    prompt = int(u.get("input_tokens") or 0) + cache_read + cache_write
    return Usage.of(
        prompt,
        int(u.get("output_tokens") or 0),
        prompt_tokens_details={"cached_tokens": cache_read, "cache_creation_tokens": cache_write},
    )


class AnthropicProvider(Provider):
    name: ClassVar[str] = "anthropic"

    def __init__(
        self,
        client: ClientPool,
        timeouts: ProviderTimeouts,
        *,
        api_key: str,
        api_version: str = "2023-06-01",
        default_max_tokens: int = 1024,
    ) -> None:
        super().__init__(client, timeouts)
        self._api_key = api_key
        self._api_version = api_version
        self._default_max_tokens = default_max_tokens

    @property
    def endpoint(self) -> str:
        return "/v1/messages"

    def headers(self) -> dict[str, str]:
        return {"x-api-key": self._api_key, "anthropic-version": self._api_version}

    # ------------------------------------------------------------------------------------- request
    def unsupported_features(self, req: ChatCompletionRequest) -> list[str]:
        out: list[str] = []
        if req.n is not None and req.n > 1:
            out.append("n>1")
        if req.logprobs or req.top_logprobs:
            out.append("logprobs")
        if req.seed is not None:
            out.append("seed")
        if req.response_format is not None and req.response_format.type != "text":
            out.append(f"response_format:{req.response_format.type}")
        for m in req.messages:
            for part in m.parts():
                if isinstance(part, TextPart):
                    continue
                if isinstance(part, ImageUrlPart) and m.role in ("user", "tool"):
                    if not (_DATA_URL.match(part.image_url.url) or part.image_url.url.startswith("http")):
                        out.append("image_url:unsupported_scheme")
                    continue
                out.append(f"content:{part.type}@{m.role}")
        return sorted(set(out))

    def build_payload(self, req: ChatCompletionRequest, model: str, *, stream: bool) -> dict[str, Any]:
        system: list[str] = []
        messages: list[dict[str, Any]] = []
        for m in req.messages:
            if m.role in ("system", "developer"):
                if text := m.text():
                    system.append(text)
                continue
            role, blocks = self._convert_message(m)
            if not blocks:
                continue
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].extend(blocks)
            else:
                messages.append({"role": role, "content": blocks})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": req.max_output_tokens() or self._default_max_tokens,
            "stream": stream,
        }
        if system:
            payload["system"] = "\n\n".join(system)
        if req.temperature is not None:
            payload["temperature"] = min(req.temperature, 1.0)
        elif req.top_p is not None:
            payload["top_p"] = req.top_p
        if stops := [s for s in req.stop_list() if s.strip()]:
            payload["stop_sequences"] = stops
        if req.user:
            payload["metadata"] = {"user_id": req.user}
        if req.tools:
            payload["tools"] = [
                {
                    "name": t.function.name,
                    **({"description": t.function.description} if t.function.description else {}),
                    "input_schema": t.function.parameters or {"type": "object", "properties": {}},
                }
                for t in req.tools
            ]
            if (choice := self._tool_choice(req)) is not None:
                payload["tool_choice"] = choice
        return payload

    def _tool_choice(self, req: ChatCompletionRequest) -> dict[str, Any] | None:
        tc = req.tool_choice
        choice: dict[str, Any] | None
        if tc is None:
            choice = {"type": "auto"} if req.parallel_tool_calls is False else None
        elif isinstance(tc, NamedToolChoice):
            choice = {"type": "tool", "name": tc.function.name}
        else:
            choice = {"type": {"auto": "auto", "required": "any", "none": "none"}[tc]}
        if choice is not None and req.parallel_tool_calls is False and choice["type"] != "none":
            choice["disable_parallel_tool_use"] = True
        return choice

    def _convert_message(self, m: ChatMessage) -> tuple[str, list[dict[str, Any]]]:
        if m.role == "tool":
            content: str | list[dict[str, Any]]
            parts = m.parts()
            if all(isinstance(p, TextPart) for p in parts):
                content = m.text()
            else:
                content = [self._content_block(p) for p in parts]
            return "user", [{"type": "tool_result", "tool_use_id": m.tool_call_id, "content": content}]

        if m.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if text := m.text():
                blocks.append({"type": "text", "text": text})
            for call in m.tool_calls or []:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.function.name,
                        "input": self._parse_arguments(call),
                    }
                )
            return "assistant", blocks

        # user
        return "user", [
            self._content_block(p) for p in m.parts() if not (isinstance(p, TextPart) and not p.text)
        ]

    def _content_block(self, part: Any) -> dict[str, Any]:
        if isinstance(part, TextPart):
            return {"type": "text", "text": part.text}
        if isinstance(part, ImageUrlPart):
            url = part.image_url.url
            if match := _DATA_URL.match(url):
                return {
                    "type": "image",
                    "source": {"type": "base64", "media_type": match["mime"], "data": match["data"]},
                }
            if url.startswith(("http://", "https://")):
                return {"type": "image", "source": {"type": "url", "url": url}}
        raise UnsupportedRequestError(self.name, f"unsupported content part: {getattr(part, 'type', part)!r}")

    def _parse_arguments(self, call: ToolCall) -> dict[str, Any]:
        try:
            value = json.loads(call.function.arguments or "{}")
        except ValueError as exc:
            raise UnsupportedRequestError(
                self.name, f"tool call {call.id} has non-JSON arguments; cannot map to tool_use.input"
            ) from exc
        if not isinstance(value, dict):
            raise UnsupportedRequestError(self.name, f"tool call {call.id} arguments must be a JSON object")
        return value

    # ------------------------------------------------------------------------------------ response
    def parse_response(self, data: dict[str, Any], model: str) -> ChatCompletion:
        if data.get("type") == "error":
            raise classify_stream_error(self.name, data.get("error", {}))
        texts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in data["content"]:
            if block.get("type") == "text":
                texts.append(block["text"])
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block["id"],
                        function=FunctionCall(
                            name=block["name"], arguments=dumps_compact(block.get("input", {}))
                        ),
                    )
                )
            # thinking / redacted_thinking / server-tool blocks have no OpenAI equivalent: dropped.
        text = "".join(texts)
        message = ResponseMessage(
            content=text if (text or not tool_calls) else None, tool_calls=tool_calls or None
        )
        return ChatCompletion(
            id=f"chatcmpl-{data['id']}",
            model=data.get("model", model),
            choices=[
                Choice(index=0, message=message, finish_reason=map_stop_reason(data.get("stop_reason")))
            ],
            usage=usage_from_anthropic(data.get("usage", {})),
        )

    async def parse_stream(self, resp: httpx.Response, model: str) -> AsyncIterator[ChatCompletionChunk]:
        factory: ChunkFactory | None = None
        usage: dict[str, Any] = {}
        tool_index: dict[int, int] = {}  # Anthropic content-block index → OpenAI tool_calls index

        async for event in iter_sse(resp.aiter_lines()):
            data = load_json_object(self.name, event.data)
            etype = data.get("type") or event.event

            if etype == "ping":
                continue
            if etype == "error":
                partial = usage_from_anthropic(usage) if usage else None
                raise classify_stream_error(self.name, data.get("error", {}), partial)

            if etype == "message_start":
                msg = data["message"]
                factory = ChunkFactory(f"chatcmpl-{msg['id']}", msg.get("model", model))
                usage.update(msg.get("usage") or {})
                yield factory.delta(role=True, content="")
                continue
            if factory is None:
                raise ProviderResponseError(self.name, f"stream event {etype!r} before message_start")

            if etype == "content_block_start":
                block = data["content_block"]
                if block.get("type") == "tool_use":
                    idx = tool_index[data["index"]] = len(tool_index)
                    yield factory.delta(
                        tool_calls=[
                            ToolCallDelta(
                                index=idx,
                                id=block["id"],
                                type="function",
                                function=ToolCallFunctionDelta(name=block["name"], arguments=""),
                            )
                        ]
                    )
                elif block.get("type") == "text" and block.get("text"):
                    yield factory.delta(content=block["text"])
            elif etype == "content_block_delta":
                delta = data["delta"]
                if delta.get("type") == "text_delta":
                    yield factory.delta(content=delta["text"])
                elif delta.get("type") == "input_json_delta" and data["index"] in tool_index:
                    yield factory.delta(
                        tool_calls=[
                            ToolCallDelta(
                                index=tool_index[data["index"]],
                                function=ToolCallFunctionDelta(arguments=delta.get("partial_json", "")),
                            )
                        ]
                    )
                # thinking_delta / signature_delta / citations_delta: no OpenAI equivalent.
            elif etype == "message_delta":
                usage.update({k: v for k, v in (data.get("usage") or {}).items() if v is not None})
                stop = map_stop_reason((data.get("delta") or {}).get("stop_reason"))
                if stop is not None:
                    yield factory.delta(finish_reason=stop)
            elif etype == "message_stop":
                yield factory.usage(usage_from_anthropic(usage))
                return
            # content_block_stop and unknown future events are ignored.

        raise ProviderResponseError(
            self.name,
            "stream ended before message_stop",
            partial_usage=usage_from_anthropic(usage) if usage else None,
        )

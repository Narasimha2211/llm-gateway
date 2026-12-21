"""Ollama native chat adapter (``POST /api/chat``, NDJSON streaming).

Request translation:
  * ``developer`` → ``system``. Content parts are flattened to text, and image data URLs go into
    ``images`` (base64). Remote image URLs are unsupported (Ollama doesn't fetch URLs).
  * Assistant ``tool_calls`` arguments are sent as JSON *objects* (Ollama's format).
    ``tool`` messages carry ``tool_name``, resolved from the earlier assistant call id.
  * Sampling params → ``options`` (``num_predict``, ``temperature``, ``top_p``, ``stop``, ``seed``,
    penalties).
  * ``response_format`` json_object → ``format: "json"``; json_schema → ``format: <schema>``.
  * ``tool_choice="none"`` drops the tools. ``required`` / named choices are unsupported.

Response translation: Ollama has no tool-call ids (or only sometimes), so missing ones are generated.
Usage comes from ``prompt_eval_count`` / ``eval_count`` in the final (``done: true``) object.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any, ClassVar

import httpx

from gateway.providers.base import (
    ChunkFactory,
    Provider,
    dumps_compact,
    new_completion_id,
    new_tool_call_id,
)
from gateway.providers.errors import ProviderResponseError, UnsupportedRequestError, classify_stream_error
from gateway.providers.streaming import iter_ndjson
from gateway.schemas.openai import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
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

_DATA_URL = re.compile(r"^data:image/[\w.+-]+;base64,(?P<data>.+)$", re.DOTALL)


def _finish_reason(done_reason: str | None, had_tool_calls: bool) -> str:
    if had_tool_calls:
        return "tool_calls"
    return "length" if done_reason == "length" else "stop"


def _usage(obj: dict[str, Any]) -> Usage:
    return Usage.of(int(obj.get("prompt_eval_count") or 0), int(obj.get("eval_count") or 0))


def _arguments_json(args: Any) -> str:
    return args if isinstance(args, str) else dumps_compact(args if args is not None else {})


class OllamaProvider(Provider):
    name: ClassVar[str] = "ollama"

    @property
    def endpoint(self) -> str:
        return "/api/chat"

    # ------------------------------------------------------------------------------------- request
    def unsupported_features(self, req: ChatCompletionRequest) -> list[str]:
        out: list[str] = []
        if req.n is not None and req.n > 1:
            out.append("n>1")
        if req.logprobs or req.top_logprobs:
            out.append("logprobs")
        if req.tools and (req.tool_choice == "required" or isinstance(req.tool_choice, NamedToolChoice)):
            out.append("tool_choice:forced")
        for m in req.messages:
            for part in m.parts():
                if isinstance(part, TextPart):
                    continue
                if isinstance(part, ImageUrlPart):
                    if not _DATA_URL.match(part.image_url.url):
                        out.append("image_url:remote")
                    continue
                out.append(f"content:{part.type}")
        return sorted(set(out))

    def build_payload(self, req: ChatCompletionRequest, model: str, *, stream: bool) -> dict[str, Any]:
        tool_names: dict[str, str] = {}
        messages: list[dict[str, Any]] = []
        for m in req.messages:
            msg: dict[str, Any] = {"role": "system" if m.role == "developer" else m.role, "content": m.text()}
            images = [self._image_b64(p) for p in m.parts() if isinstance(p, ImageUrlPart)]
            if images:
                msg["images"] = images
            if m.tool_calls:
                msg["tool_calls"] = []
                for call in m.tool_calls:
                    tool_names[call.id] = call.function.name
                    msg["tool_calls"].append(
                        {"function": {"name": call.function.name, "arguments": self._parse_arguments(call)}}
                    )
            if m.role == "tool" and m.tool_call_id in tool_names:
                msg["tool_name"] = tool_names[m.tool_call_id]
            messages.append(msg)

        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
        options = {
            k: v
            for k, v in {
                "num_predict": req.max_output_tokens(),
                "temperature": req.temperature,
                "top_p": req.top_p,
                "seed": req.seed,
                "presence_penalty": req.presence_penalty,
                "frequency_penalty": req.frequency_penalty,
                "stop": req.stop_list() or None,
            }.items()
            if v is not None
        }
        if options:
            payload["options"] = options
        if req.tools and req.tool_choice != "none":
            payload["tools"] = [t.model_dump(exclude_none=True) for t in req.tools]
        if req.response_format is not None:
            if req.response_format.type == "json_object":
                payload["format"] = "json"
            elif req.response_format.type == "json_schema":
                schema = (req.response_format.json_schema or {}).get("schema")
                payload["format"] = schema if schema else "json"
        return payload

    def _image_b64(self, part: ImageUrlPart) -> str:
        if match := _DATA_URL.match(part.image_url.url):
            return match["data"]
        raise UnsupportedRequestError(self.name, "remote image URLs are not supported")

    def _parse_arguments(self, call: ToolCall) -> Any:
        try:
            return json.loads(call.function.arguments or "{}")
        except ValueError as exc:
            raise UnsupportedRequestError(self.name, f"tool call {call.id} has non-JSON arguments") from exc

    # ------------------------------------------------------------------------------------ response
    def _tool_calls(self, raw: list[dict[str, Any]] | None) -> list[ToolCall]:
        return [
            ToolCall(
                id=tc.get("id") or new_tool_call_id(),
                function=FunctionCall(
                    name=tc["function"]["name"], arguments=_arguments_json(tc["function"].get("arguments"))
                ),
            )
            for tc in raw or []
        ]

    def parse_response(self, data: dict[str, Any], model: str) -> ChatCompletion:
        if "error" in data:
            raise classify_stream_error(self.name, data["error"])
        msg = data.get("message") or {}
        tool_calls = self._tool_calls(msg.get("tool_calls"))
        content = msg.get("content") or ""
        return ChatCompletion(
            id=new_completion_id(),
            model=data.get("model", model),
            choices=[
                Choice(
                    index=0,
                    message=ResponseMessage(
                        content=content if (content or not tool_calls) else None,
                        tool_calls=tool_calls or None,
                    ),
                    finish_reason=_finish_reason(data.get("done_reason"), bool(tool_calls)),
                )
            ],
            usage=_usage(data),
        )

    async def parse_stream(self, resp: httpx.Response, model: str) -> AsyncIterator[ChatCompletionChunk]:
        factory: ChunkFactory | None = None
        n_tools = 0
        async for obj in iter_ndjson(self.name, resp.aiter_lines()):
            if "error" in obj:
                raise classify_stream_error(self.name, obj["error"])
            if factory is None:
                factory = ChunkFactory(new_completion_id(), obj.get("model", model))
                yield factory.delta(role=True, content="")

            msg = obj.get("message") or {}
            if content := msg.get("content"):
                yield factory.delta(content=content)
            for call in self._tool_calls(msg.get("tool_calls")):
                yield factory.delta(
                    tool_calls=[
                        ToolCallDelta(
                            index=n_tools,
                            id=call.id,
                            type="function",
                            function=ToolCallFunctionDelta(
                                name=call.function.name, arguments=call.function.arguments
                            ),
                        )
                    ]
                )
                n_tools += 1

            if obj.get("done"):
                yield factory.delta(finish_reason=_finish_reason(obj.get("done_reason"), n_tools > 0))
                yield factory.usage(_usage(obj))
                return

        raise ProviderResponseError(self.name, "stream ended before done=true")

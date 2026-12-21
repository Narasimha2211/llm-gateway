"""Scriptable fake providers for router and API tests (no HTTP)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from gateway.providers.base import ChunkFactory
from gateway.providers.errors import ProviderError
from gateway.schemas.openai import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    Choice,
    ResponseMessage,
    Usage,
)


def completion(
    text: str = "hello", *, model: str = "m", prompt: int = 10, completion_tokens: int = 5
) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-fake",
        model=model,
        choices=[Choice(index=0, message=ResponseMessage(content=text), finish_reason="stop")],
        usage=Usage.of(prompt, completion_tokens),
    )


@dataclass
class Delay:
    seconds: float


StreamStep = ChatCompletionChunk | ProviderError | Delay


def stream_script(
    pieces: Sequence[str],
    *,
    model: str = "m",
    cid: str = "chatcmpl-s",
    prompt: int = 10,
    completion_tokens: int | None = None,
    fail_after: ProviderError | None = None,
) -> list[StreamStep]:
    """role chunk, one chunk per piece, then finish + usage, or ``fail_after`` instead of the ending."""
    f = ChunkFactory(cid, model)
    steps: list[StreamStep] = [f.delta(role=True, content="")]
    steps += [f.delta(content=p) for p in pieces]
    if fail_after is not None:
        steps.append(fail_after)
        return steps
    steps.append(f.delta(finish_reason="stop"))
    steps.append(
        f.usage(Usage.of(prompt, completion_tokens if completion_tokens is not None else len(pieces)))
    )
    return steps


@dataclass
class FakeProvider:
    """Each call consumes the next scripted behaviour (the last one repeats).

    complete script items: ``ChatCompletion`` | ``ProviderError``
    stream script items:   ``list[StreamStep]`` | ``ProviderError`` (raised before any chunk)
    """

    name: str
    complete_script: list[ChatCompletion | ProviderError] = field(default_factory=list)
    stream_scripts: list[list[StreamStep] | ProviderError] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    calls: int = 0
    closed_streams: int = 0
    models: list[str] = field(default_factory=list)

    def unsupported_features(self, req: ChatCompletionRequest) -> list[str]:
        return list(self.unsupported)

    def _next(self, script: list[Any]) -> Any:
        self.calls += 1
        assert script, f"{self.name}: no scripted behaviour"
        return script.pop(0) if len(script) > 1 else script[0]

    async def complete(self, req: ChatCompletionRequest, model: str) -> ChatCompletion:
        self.models.append(model)
        item = self._next(self.complete_script)
        if isinstance(item, ProviderError):
            raise item
        return item  # type: ignore[no-any-return]

    async def stream(self, req: ChatCompletionRequest, model: str) -> AsyncIterator[ChatCompletionChunk]:
        self.models.append(model)
        item = self._next(self.stream_scripts)
        if isinstance(item, ProviderError):
            raise item
        try:
            for step in item:
                if isinstance(step, Delay):
                    await asyncio.sleep(step.seconds)
                elif isinstance(step, ProviderError):
                    raise step
                else:
                    yield step
        finally:
            self.closed_streams += 1

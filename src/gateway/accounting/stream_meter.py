"""Meters a stream as it is delivered: TTFT, delivered text, and usage at the end.

Usage priority:
  1. The provider's own usage chunk (exact). ``usage_source = "provider"``.
  2. If the stream ended without one (crash, client disconnect): prompt tokens from the provider's partial
     usage if it reported any, else the pre-call count, plus completion tokens counted from the text the
     client actually received. ``usage_source = "estimated"``. Only delivered tokens are billed.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from gateway.accounting.tokenizer import TokenCounter
from gateway.schemas.openai import ChatCompletionChunk, Usage


@dataclass(frozen=True, slots=True)
class MeteredUsage:
    prompt_tokens: int
    completion_tokens: int
    source: str  # provider | estimated

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def is_meaningful(chunk: ChatCompletionChunk) -> bool:
    """True if the chunk carries output the client must see. Role-only preambles don't count."""
    if chunk.usage is not None:
        return True
    for choice in chunk.choices:
        d = choice.delta
        if d.content or d.tool_calls or choice.finish_reason:
            return True
    return False


class StreamMeter:
    def __init__(
        self,
        counter: TokenCounter,
        prompt_tokens_estimate: int,
        *,
        started_at: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._counter = counter
        self._prompt_estimate = prompt_tokens_estimate
        self._clock = clock
        self._started = started_at if started_at is not None else clock()
        self._parts: list[str] = []
        self.provider_usage: Usage | None = None
        self.ttft_ms: int | None = None

    def observe(self, chunk: ChatCompletionChunk) -> None:
        if chunk.usage is not None:
            self.provider_usage = chunk.usage
        for choice in chunk.choices:
            d = choice.delta
            if d.content:
                self._parts.append(d.content)
            for tc in d.tool_calls or []:
                if tc.function is not None:
                    self._parts.append((tc.function.name or "") + (tc.function.arguments or ""))
            if self.ttft_ms is None and (d.content or d.tool_calls):
                self.ttft_ms = int((self._clock() - self._started) * 1000)

    @property
    def delivered_text(self) -> str:
        return "".join(self._parts)

    def final_usage(self) -> MeteredUsage:
        if self.provider_usage is not None:
            return MeteredUsage(
                self.provider_usage.prompt_tokens, self.provider_usage.completion_tokens, "provider"
            )
        return self.delivered_usage(None)

    def delivered_usage(self, partial: Usage | None) -> MeteredUsage:
        prompt = partial.prompt_tokens if partial is not None and partial.prompt_tokens > 0 else None
        return MeteredUsage(
            prompt if prompt is not None else self._prompt_estimate,
            self._counter.count(self.delivered_text),
            "estimated",
        )

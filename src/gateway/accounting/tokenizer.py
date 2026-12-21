"""Pre-call prompt token counting.

One tokenizer (tiktoken ``o200k_base``) approximates every provider. Anthropic and Llama tokenize
differently, which is why estimates carry a safety factor and are always reconciled against the
provider's reported usage at settlement.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Protocol

from gateway.schemas.openai import ChatCompletionRequest, ImageUrlPart, OtherPart

log = logging.getLogger(__name__)

MESSAGE_OVERHEAD_TOKENS = 3  # per-message framing (OpenAI chat format)
REPLY_PRIMING_TOKENS = 3
IMAGE_TOKENS = 1_000  # conservative flat estimate per image (~a 1024px high-detail image)
OTHER_PART_TOKENS = 1_000  # audio / files: unknown size, reserve generously


class TokenCounter(Protocol):
    name: str

    def count(self, text: str) -> int: ...


class HeuristicCounter:
    """~4 UTF-8 bytes per token: deterministic and dependency-free. It counts non-Latin text high,
    which is the safe direction for a reservation."""

    name = "heuristic"

    def count(self, text: str) -> int:
        return math.ceil(len(text.encode("utf-8")) / 4) if text else 0


class TiktokenCounter:
    name = "tiktoken"

    def __init__(self, encoding: str = "o200k_base") -> None:
        import tiktoken

        self._enc = tiktoken.get_encoding(encoding)  # may download once; bake into the image

    def count(self, text: str) -> int:
        return len(self._enc.encode(text, disallowed_special=())) if text else 0


def load_counter(kind: str) -> TokenCounter:
    if kind == "heuristic":
        return HeuristicCounter()
    try:
        return TiktokenCounter()
    except Exception as exc:  # offline / missing cache: degrade instead of failing requests
        log.warning("tiktoken unavailable (%s); using heuristic token counts", exc)
        return HeuristicCounter()


def count_prompt_tokens(req: ChatCompletionRequest, counter: TokenCounter) -> int:
    total = REPLY_PRIMING_TOKENS
    for m in req.messages:
        total += MESSAGE_OVERHEAD_TOKENS + counter.count(m.role) + counter.count(m.text())
        if m.name:
            total += counter.count(m.name)
        for part in m.parts():
            if isinstance(part, ImageUrlPart):
                total += IMAGE_TOKENS
            elif isinstance(part, OtherPart):
                total += OTHER_PART_TOKENS
        for call in m.tool_calls or []:
            total += counter.count(call.function.name) + counter.count(call.function.arguments)
    if req.tools:
        total += counter.count(json.dumps([t.model_dump(exclude_none=True) for t in req.tools]))
    if req.response_format is not None and req.response_format.json_schema:
        total += counter.count(json.dumps(req.response_format.json_schema))
    return total

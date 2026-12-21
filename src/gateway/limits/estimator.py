"""Pre-call token and cost estimate that admission reserves against.

  reserved_prompt  = ceil(counted_prompt * safety_factor)   (tokenizers differ across providers)
  completion       = (max_completion_tokens | max_tokens | default) * n
  cost             = max over the fallback chain of price(reserved_prompt, completion)

The worst case over the chain is reserved because the request may be served by any hop. Settlement
then charges the price of the provider that actually served it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from gateway.accounting.pricing import PricingTable, usd_to_micro
from gateway.accounting.tokenizer import TokenCounter, count_prompt_tokens
from gateway.schemas.internal import Target
from gateway.schemas.openai import ChatCompletionRequest


@dataclass(frozen=True, slots=True)
class Estimate:
    prompt_tokens: int  # raw count (used for metering fallbacks)
    reserved_prompt_tokens: int  # with safety factor (used for reservations)
    completion_tokens: int
    explicit_max_tokens: int | None
    cost_micro: int

    @property
    def total_tokens(self) -> int:
        return self.reserved_prompt_tokens + self.completion_tokens


class Estimator:
    def __init__(
        self,
        counter: TokenCounter,
        pricing: PricingTable,
        *,
        safety_factor: Decimal,
        default_max_completion_tokens: int,
    ) -> None:
        if safety_factor < 1:
            raise ValueError("safety_factor must be >= 1")
        self.counter = counter
        self.pricing = pricing
        self._safety = safety_factor
        self._default_completion = default_max_completion_tokens

    def estimate(self, req: ChatCompletionRequest, chain: Sequence[Target]) -> Estimate:
        prompt = count_prompt_tokens(req, self.counter)
        reserved_prompt = math.ceil(Decimal(prompt) * self._safety)
        explicit = req.max_output_tokens()
        completion = (explicit or self._default_completion) * (req.n or 1)
        costs = [self.pricing.cost(t, reserved_prompt, completion) for t in chain if t in self.pricing]
        cost = max(costs) if costs else Decimal(0)
        return Estimate(prompt, reserved_prompt, completion, explicit, usd_to_micro(cost))

    def fits_context(self, target: Target, est: Estimate) -> bool:
        """Can ``target`` hold the prompt plus the *explicitly* requested output? (The default output cap
        is a billing assumption, not a client requirement, so it doesn't disqualify a target.)"""
        if target not in self.pricing:
            return True
        window = self.pricing.get(target).context_window
        return est.prompt_tokens + (est.explicit_max_tokens or 0) <= window

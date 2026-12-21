"""Deadline-aware exponential backoff with full jitter.

    delay(n) = uniform(0, min(max_delay, base · 2ⁿ))   n = 0 for the first retry

Full jitter (rather than equal or decorrelated jitter) spreads retries from many gateway replicas
most evenly. An upstream ``Retry-After`` is honoured exactly. If it is longer than ``max_delay``, or longer
than the request has left, we stop retrying this provider and fall back right away instead of sleeping.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from gateway.settings import Settings

Rand = Callable[[], float]


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3  # attempts per provider, including the first
    base_delay_s: float = 0.2
    max_delay_s: float = 5.0

    @classmethod
    def from_settings(cls, s: Settings) -> RetryPolicy:
        return cls(s.retry_max_attempts, s.retry_base_delay_ms / 1000, s.retry_max_delay_ms / 1000)


class Deadline:
    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._at = clock() + seconds

    def remaining(self) -> float:
        return max(0.0, self._at - self._clock())

    @property
    def expired(self) -> bool:
        return self.remaining() <= 0


def full_jitter(retry_n: int, policy: RetryPolicy, rand: Rand = random.random) -> float:
    cap = min(policy.max_delay_s, policy.base_delay_s * (2**retry_n))
    return rand() * cap


def retry_delay(
    attempt: int,
    policy: RetryPolicy,
    deadline: Deadline,
    *,
    retry_after_s: float | None = None,
    rand: Rand = random.random,
) -> float | None:
    """Seconds to sleep before retrying after the failed attempt number ``attempt`` (0-based),
    or ``None`` to stop retrying this provider and fall back."""
    if attempt + 1 >= policy.max_attempts:
        return None
    if retry_after_s is not None:
        delay = retry_after_s
        if delay > policy.max_delay_s:
            return None
    else:
        delay = full_jitter(attempt, policy, rand)
    if delay >= deadline.remaining():
        return None
    return delay

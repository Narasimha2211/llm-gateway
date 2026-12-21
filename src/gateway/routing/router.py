"""Fallback-chain orchestration: eligibility → circuit breaker → retries with backoff → next target.

Per target, in chain order:
  1. Skip it, without network, if it isn't configured, can't honour the request's features, or the
     prompt + requested output don't fit its context window.
  2. Ask the shared breaker. If it's OPEN (or HALF_OPEN with its probe taken), skip it instantly.
  3. Call it. A provider-health failure is recorded on the breaker; any other response proves the
     provider is healthy and is recorded as success.
       CLIENT error    → raise to the caller: no retry, no fallback.
       FALLBACK error  → next target, no retry.
       RETRYABLE       → back off (full jitter / Retry-After) and retry, unless attempts or the deadline
                         ran out, or our own failure just opened the breaker; then go to the next target.

Streaming commits late: chunks are buffered until the first one with real output (content, tool call,
finish or usage). Any failure before that is a transparent failover. After the commit, failures propagate
out of ``RoutedStream.chunks()`` for the API layer to turn into an in-band error.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from opentelemetry.trace import SpanKind

from gateway.accounting.stream_meter import is_meaningful
from gateway.limits.estimator import Estimate, Estimator
from gateway.observability import tracing as tr
from gateway.providers.base import ChatProvider
from gateway.providers.errors import (
    ErrorClass,
    ProviderError,
    ProviderResponseError,
    ProviderTimeoutError,
    UnsupportedRequestError,
)
from gateway.routing.circuit_breaker import OPEN, CircuitBreaker
from gateway.routing.retry import Deadline, Rand, RetryPolicy, retry_delay
from gateway.schemas.internal import AttemptRecord, Target
from gateway.schemas.openai import ChatCompletion, ChatCompletionChunk, ChatCompletionRequest

Sleep = Callable[[float], Awaitable[None]]


class ProviderSource(Protocol):
    def get(self, name: str, /) -> ChatProvider | None: ...


class NoEligibleTargetError(Exception):
    """No target in the chain can even be attempted. ``client_fixable`` means it was the request's
    fault (unsupported feature / too large), so the API answers 400 rather than 503."""

    def __init__(self, attempts: list[AttemptRecord]) -> None:
        self.attempts = attempts
        self.client_fixable = any(a.outcome in ("skipped_unsupported", "skipped_context") for a in attempts)
        super().__init__("; ".join(f"{a.provider}: {a.outcome} {a.detail or ''}".strip() for a in attempts))


class AllTargetsFailedError(Exception):
    def __init__(
        self,
        attempts: list[AttemptRecord],
        last_error: ProviderError | None,
        *,
        retry_after_s: float | None = None,
        deadline_exceeded: bool = False,
    ) -> None:
        self.attempts = attempts
        self.last_error = last_error
        self.retry_after_s = retry_after_s
        self.deadline_exceeded = deadline_exceeded
        reason = "deadline exceeded" if deadline_exceeded else "all providers failed"
        super().__init__(f"{reason}: {last_error}" if last_error else reason)


def fallback_count(attempts: Sequence[AttemptRecord], served: Target | None) -> int:
    """Targets abandoned (failed or breaker-skipped) on the way to the served one."""
    abandoned = {
        (a.provider, a.model)
        for a in attempts
        if a.outcome in ("error", "skipped_breaker")
        and (served is None or (a.provider, a.model) != (served.provider, served.model))
    }
    return len(abandoned)


@dataclass(slots=True)
class RouteResult:
    completion: ChatCompletion
    target: Target
    attempts: list[AttemptRecord]


async def _aclose(it: object) -> None:
    aclose = getattr(it, "aclose", None)
    if aclose is not None:
        await aclose()


class RoutedStream:
    """A committed stream: replays the buffered preamble, then relays the provider stream."""

    def __init__(
        self,
        source: AsyncIterator[ChatCompletionChunk],
        buffered: list[ChatCompletionChunk],
        target: Target,
        attempts: list[AttemptRecord],
        breaker: CircuitBreaker,
    ) -> None:
        self._source = source
        self._buffered = buffered
        self.target = target
        self.attempts = attempts
        self._breaker = breaker

    async def chunks(self) -> AsyncGenerator[ChatCompletionChunk]:
        try:
            buffered, self._buffered = self._buffered, []
            for chunk in buffered:
                yield chunk
            async for chunk in self._source:
                yield chunk
        except ProviderError as err:
            self.attempts.append(
                AttemptRecord(
                    self.target.provider,
                    self.target.model,
                    "error_mid_stream",
                    status_code=err.status_code,
                    error_kind=err.kind,
                    detail=err.message[:200],
                )
            )
            if err.counts_for_breaker:
                await self._breaker.record(self.target.provider, success=False)
            raise
        finally:
            await _aclose(self._source)

    async def aclose(self) -> None:
        await _aclose(self._source)


class Router:
    def __init__(
        self,
        providers: ProviderSource,
        breaker: CircuitBreaker,
        policy: RetryPolicy,
        estimator: Estimator,
        *,
        sleep: Sleep = asyncio.sleep,
        rand: Rand = random.random,
    ) -> None:
        self._providers = providers
        self._breaker = breaker
        self._policy = policy
        self._estimator = estimator
        self._sleep = sleep
        self._rand = rand

    def plan(
        self, req: ChatCompletionRequest, chain: Sequence[Target], est: Estimate
    ) -> list[tuple[Target, AttemptRecord | None]]:
        """Chain order preserved: each target with ``None`` (eligible) or the record of why it's skipped."""
        out: list[tuple[Target, AttemptRecord | None]] = []
        for t in chain:
            provider = self._providers.get(t.provider)
            skip: AttemptRecord | None = None
            if provider is None:
                skip = AttemptRecord(t.provider, t.model, "skipped_unconfigured")
            elif unsupported := provider.unsupported_features(req):
                skip = AttemptRecord(
                    t.provider, t.model, "skipped_unsupported", detail=", ".join(unsupported)
                )
            elif not self._estimator.fits_context(t, est):
                skip = AttemptRecord(t.provider, t.model, "skipped_context")
            out.append((t, skip))
        return out

    async def complete(
        self, req: ChatCompletionRequest, chain: Sequence[Target], est: Estimate, deadline: Deadline
    ) -> RouteResult:
        async def call(provider: ChatProvider, target: Target) -> ChatCompletion:
            return await provider.complete(req, target.model)

        def describe(c: ChatCompletion) -> dict[str, Any]:
            return {
                tr.RESPONSE_MODEL: c.model,
                tr.RESPONSE_ID: c.id,
                tr.INPUT_TOKENS: c.usage.prompt_tokens if c.usage else None,
                tr.OUTPUT_TOKENS: c.usage.completion_tokens if c.usage else None,
                tr.FINISH_REASONS: [ch.finish_reason for ch in c.choices if ch.finish_reason] or None,
            }

        completion, target, attempts = await self._run(req, chain, est, deadline, call, describe)
        return RouteResult(completion, target, attempts)

    async def open_stream(
        self, req: ChatCompletionRequest, chain: Sequence[Target], est: Estimate, deadline: Deadline
    ) -> RoutedStream:
        """Fail over until some provider produces real output; then hand back the committed stream.
        The deadline bounds the time to commit only; after that, the provider's idle timeout governs."""

        async def call(
            provider: ChatProvider, target: Target
        ) -> tuple[AsyncIterator[ChatCompletionChunk], list[ChatCompletionChunk]]:
            source = provider.stream(req, target.model)
            buffered: list[ChatCompletionChunk] = []
            try:
                while True:
                    try:
                        chunk = await anext(source)
                    except StopAsyncIteration:
                        raise ProviderResponseError(provider.name, "stream ended before any output") from None
                    buffered.append(chunk)
                    if is_meaningful(chunk):
                        return source, buffered
            except BaseException:
                await _aclose(source)
                raise

        def describe(
            v: tuple[AsyncIterator[ChatCompletionChunk], list[ChatCompletionChunk]],
        ) -> dict[str, Any]:
            first = v[1][0]
            return {
                tr.RESPONSE_MODEL: first.model,
                tr.RESPONSE_ID: first.id,
                "gateway.stream.committed": True,
            }

        (source, buffered), target, attempts = await self._run(req, chain, est, deadline, call, describe)
        return RoutedStream(source, buffered, target, attempts, self._breaker)

    async def _run[T](
        self,
        req: ChatCompletionRequest,
        chain: Sequence[Target],
        est: Estimate,
        deadline: Deadline,
        call: Callable[[ChatProvider, Target], Awaitable[T]],
        describe: Callable[[T], dict[str, Any]],
    ) -> tuple[T, Target, list[AttemptRecord]]:
        planned = self.plan(req, chain, est)
        if all(skip is not None for _, skip in planned):
            raise NoEligibleTargetError([skip for _, skip in planned if skip is not None])

        attempts: list[AttemptRecord] = []
        last_error: ProviderError | None = None
        reopen_hint: float | None = None

        for target, skip in planned:
            if skip is not None:
                attempts.append(skip)
                continue
            provider = self._providers.get(target.provider)
            assert provider is not None  # guaranteed by plan()
            permit = await self._breaker.acquire(target.provider)
            if not permit.allowed:
                attempts.append(
                    AttemptRecord(target.provider, target.model, "skipped_breaker", detail=permit.state)
                )
                hint = permit.retry_after_ms / 1000
                reopen_hint = hint if reopen_hint is None else min(reopen_hint, hint)
                continue

            for attempt in range(self._policy.max_attempts):
                if deadline.expired:
                    raise AllTargetsFailedError(
                        attempts, last_error, retry_after_s=reopen_hint, deadline_exceeded=True
                    )
                started = time.monotonic()
                try:
                    value = await self._traced(req, provider, target, attempt, deadline, call, describe)
                except TimeoutError:
                    err = ProviderTimeoutError(target.provider, "request deadline exceeded")
                    attempts.append(self._record(target, attempt, started, err))
                    await self._breaker.record(target.provider, success=False)
                    raise AllTargetsFailedError(
                        attempts, err, retry_after_s=reopen_hint, deadline_exceeded=True
                    ) from None
                except ProviderError as err:
                    last_error = err
                    attempts.append(self._record(target, attempt, started, err))
                    state = permit.state
                    if not isinstance(err, UnsupportedRequestError):
                        # Anything but a health failure means the provider answered properly.
                        state = await self._breaker.record(
                            target.provider, success=not err.counts_for_breaker
                        )
                    if err.error_class is ErrorClass.CLIENT:
                        raise
                    if err.error_class is ErrorClass.FALLBACK or state == OPEN:
                        break
                    delay = retry_delay(
                        attempt, self._policy, deadline, retry_after_s=err.retry_after_s, rand=self._rand
                    )
                    if delay is None:
                        break
                    await self._sleep(delay)
                else:
                    attempts.append(self._record(target, attempt, started, None))
                    await self._breaker.record(target.provider, success=True)
                    return value, target, attempts

        raise AllTargetsFailedError(attempts, last_error, retry_after_s=reopen_hint)

    @staticmethod
    async def _traced[T](
        req: ChatCompletionRequest,
        provider: ChatProvider,
        target: Target,
        attempt: int,
        deadline: Deadline,
        call: Callable[[ChatProvider, Target], Awaitable[T]],
        describe: Callable[[T], dict[str, Any]],
    ) -> T:
        """One provider attempt as a CLIENT span with GenAI semantic-convention attributes."""
        with tr.tracer().start_as_current_span(
            f"chat {target.model}",
            kind=SpanKind.CLIENT,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            tr.set_attrs(
                span,
                {
                    tr.OPERATION: "chat",
                    tr.PROVIDER: target.provider,
                    tr.SYSTEM: target.provider,
                    tr.REQUEST_MODEL: target.model,
                    tr.MAX_TOKENS: req.max_output_tokens(),
                    tr.TEMPERATURE: req.temperature,
                    tr.TOP_P: req.top_p,
                    "gateway.retry_n": attempt,
                },
            )
            try:
                async with asyncio.timeout(deadline.remaining()):
                    value = await call(provider, target)
            except TimeoutError:
                tr.record_error(span, "deadline_exceeded", "request deadline exceeded")
                raise
            except ProviderError as err:
                if err.status_code is not None:
                    span.set_attribute("http.response.status_code", err.status_code)
                tr.record_error(span, err.kind, err.message)
                raise
            except BaseException as exc:  # cancellation (client gone) or a bug
                tr.record_error(span, type(exc).__name__, "attempt aborted")
                raise
            tr.set_attrs(span, describe(value))
            return value

    @staticmethod
    def _record(target: Target, attempt: int, started: float, err: ProviderError | None) -> AttemptRecord:
        latency = int((time.monotonic() - started) * 1000)
        if err is None:
            return AttemptRecord(
                target.provider, target.model, "success", retry_n=attempt, latency_ms=latency
            )
        return AttemptRecord(
            target.provider,
            target.model,
            "error",
            retry_n=attempt,
            latency_ms=latency,
            status_code=err.status_code,
            error_kind=err.kind,
            detail=err.message[:200],
        )

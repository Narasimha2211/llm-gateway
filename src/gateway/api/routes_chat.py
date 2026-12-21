"""``POST /v1/chat/completions``: auth → validate → estimate → admit → route → respond → settle → audit.

Settlement invariant: once a reservation exists, every exit path settles it exactly once.
  * success                      → actual provider usage at the served provider's price
  * error before any output      → 0 (full refund; the RPM slot stays consumed)
  * mid-stream crash/disconnect  → prompt + completion tokens actually delivered
"""

from __future__ import annotations

import contextlib
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import anyio
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind
from starlette.types import Receive, Scope, Send

from gateway.accounting.pricing import PricingNotFoundError, usd_to_micro
from gateway.accounting.stream_meter import MeteredUsage, StreamMeter
from gateway.api.deps import AppState, authenticate, get_state
from gateway.api.errors import GatewayError, retry_after_header
from gateway.api.sse import DONE, PING, chunk_dict, sse_data, with_keepalive
from gateway.limits.admission import AdmissionDeniedError, AdmissionUnavailableError, Reservation
from gateway.limits.estimator import Estimate
from gateway.observability import tracing as tr
from gateway.observability.logging import bind_request
from gateway.observability.metrics import UNKNOWN_MODEL
from gateway.providers.errors import ClientRequestError, ProviderError
from gateway.routing.retry import Deadline
from gateway.routing.router import AllTargetsFailedError, NoEligibleTargetError, RoutedStream, fallback_count
from gateway.schemas.internal import RequestRecord, Target, TeamContext
from gateway.schemas.openai import ChatCompletionChunk, ChatCompletionRequest, Usage

log = logging.getLogger(__name__)

router = APIRouter()


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    team: TeamContext = Depends(authenticate),
    state: AppState = Depends(get_state),
) -> Response:
    started = time.monotonic()
    # Always server-generated: a client-chosen id could replay admit.lua's idempotency ("duplicate").
    request_id = f"req_{uuid.uuid4().hex}"
    record = RequestRecord(
        id=uuid.uuid4(),
        created_at=datetime.now(UTC),
        request_id=request_id,
        team_id=team.team_id,
        api_key_id=team.api_key_id,
        requested_model=body.model,
        is_stream=body.stream,
    )
    span, owns_span = _server_span(request)
    tr.set_attrs(
        span,
        {
            tr.OPERATION: "chat",
            tr.REQUEST_MODEL: body.model,
            "gateway.request_id": request_id,
            "gateway.team": team.team_name,
            "gateway.stream": body.stream,
        },
    )
    ids = tr.trace_ids(span)
    bind_request(request_id=request_id, team=team.team_name, **({"trace_id": ids[0]} if ids else {}))
    ctx = _Ctx(state, team, body, record, started, span, owns_span)
    with (
        trace.use_span(span, end_on_exit=False, record_exception=False, set_status_on_exception=False)
        if owns_span
        else contextlib.nullcontext()
    ):
        try:
            return await _handle(ctx)
        except BaseException as exc:
            if not ctx.finished:  # an unexpected error: still account for the request
                record.status, record.http_status = "upstream_error", 500
                record.error_message = repr(exc)[:500]
                ctx.finish()
            raise


def _server_span(request: Request) -> tuple[Span, bool]:
    """FastAPI's built-in telemetry already opens the HTTP SERVER span (continuing any incoming
    ``traceparent``) and ends it after the last body byte, so streams are covered. Enrich that span;
    open our own only when FastAPI's tracing is off."""
    telemetry = request.scope.get("fastapi.telemetry")
    span = getattr(telemetry, "span", None)
    if isinstance(span, Span) and span.is_recording():
        return span, False
    own = tr.tracer().start_span(
        "POST /v1/chat/completions", context=tr.extract_context(request.headers), kind=SpanKind.SERVER
    )
    return own, True


async def _handle(ctx: _Ctx) -> Response:
    state, team, body, request_id = ctx.state, ctx.team, ctx.body, ctx.record.request_id
    if not team.allows(body.model):
        raise ctx.fail(
            GatewayError(403, f"Model '{body.model}' is not allowed for this key.", code="model_not_allowed"),
            "client_error",
        )
    chain = state.routing.resolve(body.model)
    if chain is None:
        raise ctx.fail(
            GatewayError(404, f"The model '{body.model}' does not exist.", code="model_not_found"),
            "client_error",
        )

    est = state.estimator.estimate(body, chain)
    with tr.tracer().start_as_current_span("admission") as adm:
        adm.set_attribute("gateway.estimate.tokens", est.total_tokens)
        adm.set_attribute("gateway.estimate.cost_micro_usd", est.cost_micro)
        try:
            resv = await state.admission.admit(team, request_id, est)
        except AdmissionDeniedError as exc:
            adm.set_attribute("gateway.admission.result", exc.reason)
            raise ctx.fail(_denied(exc), "budget_exceeded" if exc.is_budget else "rate_limited") from None
        except AdmissionUnavailableError:
            adm.set_attribute("gateway.admission.result", "unavailable")
            raise ctx.fail(
                GatewayError(503, "rate limiter unavailable", type="server_error"), "upstream_error"
            ) from None
        adm.set_attribute("gateway.admission.result", "admitted" if resv.tracked else "admitted_untracked")

    deadline = Deadline(state.settings.request_deadline_s)
    if body.stream:
        return await ctx.stream(chain, est, resv, deadline)
    return await ctx.complete(chain, est, resv, deadline)


def _denied(exc: AdmissionDeniedError) -> GatewayError:
    if exc.is_budget:
        period = "daily" if exc.reason == "budget_daily" else "monthly"
        return GatewayError(
            402, f"Team {period} budget exceeded.", type="insufficient_quota", code=f"{exc.reason}_exceeded"
        )
    what = "requests" if exc.reason == "rpm" else "tokens"
    retry = None if exc.retry_after_ms < 0 else exc.retry_after_ms / 1000
    return GatewayError(
        429,
        f"Rate limit reached for {what} per minute.",
        type="rate_limit_error",
        code=f"{exc.reason}_exceeded",
        headers=retry_after_header(retry),
    )


def _route_error(exc: BaseException) -> tuple[GatewayError, str] | None:
    if isinstance(exc, ClientRequestError):
        status = exc.status_code if exc.status_code and 400 <= exc.status_code < 500 else 400
        return GatewayError(
            status, exc.message, code=exc.code, extra={"provider": exc.provider}
        ), "client_error"
    if isinstance(exc, NoEligibleTargetError):
        if exc.client_fixable:
            return GatewayError(
                400, f"No provider can serve this request: {exc}", code="unsupported_request"
            ), "client_error"
        return GatewayError(
            503, "No provider is configured for this model.", type="server_error", code="no_provider"
        ), "upstream_error"
    if isinstance(exc, AllTargetsFailedError):
        summary = [a.to_dict() for a in exc.attempts]
        code = "deadline_exceeded" if exc.deadline_exceeded else "all_providers_failed"
        return (
            GatewayError(
                503 if not exc.deadline_exceeded else 504,
                "All upstream providers failed."
                if not exc.deadline_exceeded
                else "Request deadline exceeded.",
                type="upstream_error",
                code=code,
                headers=retry_after_header(exc.retry_after_s),
                extra={"attempts": summary},
            ),
            "upstream_error",
        )
    return None


class _Ctx:
    """Per-request state shared by the JSON and streaming paths."""

    def __init__(
        self,
        state: AppState,
        team: TeamContext,
        body: ChatCompletionRequest,
        record: RequestRecord,
        started: float,
        span: Span,
        owns_span: bool = True,
    ) -> None:
        self.state = state
        self.team = team
        self.body = body
        self.record = record
        self.started = started
        self.span = span
        self.owns_span = owns_span
        self.finished = False

    # ------------------------------------------------------------------------------------ helpers
    def fail(self, err: GatewayError, status: str) -> GatewayError:
        r = self.record
        r.status, r.http_status, r.error_message, r.error_code = status, err.status, err.message, err.code
        err.headers.setdefault("x-request-id", r.request_id)
        self.finish()
        return err

    def finish(self) -> None:
        """Exactly once per request: audit record, metrics, root span, and the summary log line."""
        if self.finished:
            return
        self.finished = True
        r = self.record
        r.latency_ms = int((time.monotonic() - self.started) * 1000)
        try:
            self.state.audit.enqueue(r)
        except Exception:  # the audit path must never break a request
            log.exception("audit enqueue failed")
        model_label = r.requested_model if r.requested_model in self.state.routing.aliases else UNKNOWN_MODEL
        try:
            self.state.metrics.observe_request(r, team=self.team.team_name, model_label=model_label)
        except Exception:
            log.exception("metrics update failed")
        self._end_span()
        log.log(
            logging.WARNING if r.http_status >= 500 or r.status == "partial_stream" else logging.INFO,
            "request completed",
            extra={
                "model": r.requested_model,
                "provider": r.served_provider,
                "served_model": r.served_model,
                "status": r.status,
                "http_status": r.http_status,
                "stream": r.is_stream,
                "fallbacks": r.fallback_count,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "cost_usd": None if r.cost_usd is None else str(r.cost_usd),
                "ttft_ms": r.ttft_ms,
                "latency_ms": r.latency_ms,
                "error": r.error_message,
            },
        )

    def _end_span(self) -> None:
        r, span = self.record, self.span
        tr.set_attrs(
            span,
            {
                tr.PROVIDER: r.served_provider,
                tr.SYSTEM: r.served_provider,
                tr.RESPONSE_MODEL: r.served_model,
                tr.INPUT_TOKENS: r.prompt_tokens,
                tr.OUTPUT_TOKENS: r.completion_tokens,
                "http.response.status_code": r.http_status,
                "gateway.status": r.status,
                "gateway.fallbacks": r.fallback_count,
                "gateway.usage_source": r.usage_source,
                "gateway.cost_usd": None if r.cost_usd is None else str(r.cost_usd),  # string: no floats
                "gateway.ttft_ms": r.ttft_ms,
            },
        )
        if r.http_status >= 500 or r.status == "partial_stream":
            tr.record_error(span, r.error_code or r.status, r.error_message or r.status)
        if self.owns_span:
            span.end()

    def _cost(self, target: Target, usage: MeteredUsage) -> Decimal:
        try:
            return self.state.pricing.cost(target, usage.prompt_tokens, usage.completion_tokens)
        except PricingNotFoundError:
            log.error("no pricing for %s/%s; billing 0", target.provider, target.model)
            return Decimal(0)

    async def _settle(self, resv: Reservation, target: Target | None, usage: MeteredUsage | None) -> Decimal:
        cost = Decimal(0) if target is None or usage is None else self._cost(target, usage)
        tokens = 0 if usage is None else usage.total_tokens
        # Explicit parent: on the streaming path this runs after the endpoint's span context is gone.
        span = tr.tracer().start_span("settle", context=trace.set_span_in_context(self.span))
        try:
            settled = await self.state.admission.settle(
                resv, actual_tokens=tokens, actual_cost_micro=usd_to_micro(cost)
            )
            tr.set_attrs(
                span,
                {
                    "gateway.settle.tokens": tokens,
                    "gateway.settle.cost_usd": str(cost),
                    "gateway.settled": settled,
                },
            )
        finally:
            span.end()
        return cost

    def _apply_usage(self, target: Target, usage: MeteredUsage, cost: Decimal) -> None:
        r = self.record
        r.served_provider, r.served_model = target.provider, target.model
        r.prompt_tokens, r.completion_tokens = usage.prompt_tokens, usage.completion_tokens
        r.usage_source, r.cost_usd = usage.source, cost

    def _headers(self, resv: Reservation, target: Target, fallbacks: int) -> dict[str, str]:
        h = {
            "x-request-id": self.record.request_id,
            "x-gateway-provider": target.provider,
            "x-gateway-model": target.model,
            "x-gateway-fallbacks": str(fallbacks),
        }
        if ids := tr.trace_ids(self.span):
            h["x-trace-id"] = ids[0]
        if resv.rpm_remaining >= 0:
            h["x-ratelimit-remaining-requests"] = str(resv.rpm_remaining)
        if resv.tpm_remaining >= 0:
            h["x-ratelimit-remaining-tokens"] = str(resv.tpm_remaining)
        return h

    async def _route_failed(self, exc: BaseException, resv: Reservation) -> BaseException:
        await self._settle(resv, None, None)  # nothing billable was produced: refund
        mapped = _route_error(exc)
        if mapped is None:
            self.record.status, self.record.http_status = "upstream_error", 500
            self.record.error_message = repr(exc)[:500]
            self.finish()
            return exc
        err, status = mapped
        if isinstance(exc, NoEligibleTargetError | AllTargetsFailedError):
            self.record.attempts = exc.attempts
        return self.fail(err, status)

    # ----------------------------------------------------------------------------------- non-stream
    async def complete(
        self, chain: tuple[Target, ...], est: Estimate, resv: Reservation, deadline: Deadline
    ) -> Response:
        try:
            result = await self.state.router.complete(self.body, chain, est, deadline)
        except BaseException as exc:
            raise await self._route_failed(exc, resv) from None

        completion = result.completion
        if completion.usage is not None:
            usage = MeteredUsage(
                completion.usage.prompt_tokens, completion.usage.completion_tokens, "provider"
            )
        else:
            text = "".join(c.message.content or "" for c in completion.choices)
            usage = MeteredUsage(est.prompt_tokens, self.state.estimator.counter.count(text), "estimated")
            completion.usage = Usage.of(usage.prompt_tokens, usage.completion_tokens)
        cost = await self._settle(resv, result.target, usage)

        fallbacks = fallback_count(result.attempts, result.target)
        self.record.attempts, self.record.fallback_count = result.attempts, fallbacks
        self._apply_usage(result.target, usage, cost)
        self.finish()
        return JSONResponse(
            completion.model_dump(mode="json"), headers=self._headers(resv, result.target, fallbacks)
        )

    # -------------------------------------------------------------------------------------- stream
    async def stream(
        self, chain: tuple[Target, ...], est: Estimate, resv: Reservation, deadline: Deadline
    ) -> Response:
        try:
            routed = await self.state.router.open_stream(self.body, chain, est, deadline)
        except BaseException as exc:
            raise await self._route_failed(exc, resv) from None

        fallbacks = fallback_count(routed.attempts, routed.target)
        headers = self._headers(resv, routed.target, fallbacks) | {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
        meter = StreamMeter(self.state.estimator.counter, est.prompt_tokens, started_at=self.started)
        st = _StreamOutcome()

        async def close() -> None:
            await self._close_stream(routed, resv, meter, fallbacks, st)

        return _GuardedStreamingResponse(
            self._sse(routed, meter, st, close),
            on_close=close,
            media_type="text/event-stream",
            headers=headers,
        )

    async def _sse(
        self,
        routed: RoutedStream,
        meter: StreamMeter,
        st: _StreamOutcome,
        close: Callable[[], Awaitable[None]],
    ) -> AsyncIterator[str]:
        wants_usage = self.body.wants_usage_in_stream()
        last: ChatCompletionChunk | None = None
        chunks = routed.chunks()
        try:
            async for chunk in with_keepalive(chunks, self.state.settings.sse_keepalive_s):
                if chunk is None:
                    yield PING
                    continue
                meter.observe(chunk)
                last = chunk
                if chunk.is_usage_only and not wants_usage:
                    continue
                yield sse_data(chunk_dict(chunk))
            st.status, st.usage = "success", meter.final_usage()
            yield DONE
        except ProviderError as err:
            st.status, st.error = "partial_stream", err
            st.usage = meter.delivered_usage(err.partial_usage)
            self.span.add_event("mid_stream_error", {"provider": err.provider, "error.type": err.kind})
            if wants_usage:
                yield sse_data(self._usage_chunk(routed, last, st.usage))
            yield sse_data(self._error_chunk(routed, last, err))
            yield DONE
        finally:
            # Shielded: on client disconnect the task is being cancelled, but we must still close the
            # upstream, settle for what was delivered and write the audit record.
            with anyio.CancelScope(shield=True):
                await chunks.aclose()
                await close()

    async def _close_stream(
        self, routed: RoutedStream, resv: Reservation, meter: StreamMeter, fallbacks: int, st: _StreamOutcome
    ) -> None:
        """Idempotent. Runs from the generator's ``finally`` or, if the body was never iterated (client
        gone before the first byte), from the response wrapper: either way the request settles."""
        if st.closed:
            return
        st.closed = True
        await routed.aclose()
        usage = st.usage if st.usage is not None else meter.delivered_usage(None)  # disconnect
        cost = await self._settle(resv, routed.target, usage)
        r = self.record
        r.status = st.status
        r.http_status = 200
        r.attempts, r.fallback_count, r.ttft_ms = routed.attempts, fallbacks, meter.ttft_ms
        r.error_message = None if st.error is None else str(st.error)[:500]
        self._apply_usage(routed.target, usage, cost)
        self.finish()

    def _base(self, routed: RoutedStream, last: ChatCompletionChunk | None) -> dict[str, object]:
        return {
            "id": last.id if last else f"chatcmpl-{self.record.request_id}",
            "object": "chat.completion.chunk",
            "created": last.created if last else int(time.time()),
            "model": last.model if last else routed.target.model,
        }

    def _error_chunk(
        self, routed: RoutedStream, last: ChatCompletionChunk | None, err: ProviderError
    ) -> dict[str, object]:
        return self._base(routed, last) | {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
            "error": {
                "message": f"Upstream provider '{err.provider}' failed mid-stream: {err.message}",
                "type": "upstream_error",
                "code": err.kind,
            },
        }

    def _usage_chunk(
        self, routed: RoutedStream, last: ChatCompletionChunk | None, usage: MeteredUsage
    ) -> dict[str, object]:
        return self._base(routed, last) | {
            "choices": [],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
        }


@dataclass
class _StreamOutcome:
    status: str = "client_disconnect"  # until the stream reaches [DONE] or an upstream error
    usage: MeteredUsage | None = None
    error: ProviderError | None = None
    closed: bool = False


class _GuardedStreamingResponse(StreamingResponse):
    """Runs ``on_close`` after the response, however it ended. Needed because an async generator that
    was never started (client disconnected before the first chunk was pulled) never runs its
    ``finally``, which would leave the reservation unsettled and the upstream stream open."""

    def __init__(self, content: AsyncIterator[str], *, on_close: Callable[[], Awaitable[None]], **kw: Any):
        super().__init__(content, **kw)
        self._on_close = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self._on_close()

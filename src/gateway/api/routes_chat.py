"""``POST /v1/chat/completions``: auth → validate → estimate → admit → route → respond → settle → audit.

Settlement invariant: once a reservation exists, every exit path settles it exactly once.
  * success                      → actual provider usage at the served provider's price
  * error before any output      → 0 (full refund; the RPM slot stays consumed)
  * mid-stream crash/disconnect  → prompt + completion tokens actually delivered
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import anyio
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from gateway.accounting.pricing import PricingNotFoundError, usd_to_micro
from gateway.accounting.stream_meter import MeteredUsage, StreamMeter
from gateway.api.deps import AppState, authenticate, get_state
from gateway.api.errors import GatewayError, retry_after_header
from gateway.api.sse import DONE, PING, chunk_dict, sse_data, with_keepalive
from gateway.limits.admission import AdmissionDeniedError, AdmissionUnavailableError, Reservation
from gateway.limits.estimator import Estimate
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
    ctx = _Ctx(state, team, body, record, started)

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
    try:
        resv = await state.admission.admit(team, request_id, est)
    except AdmissionDeniedError as exc:
        raise ctx.fail(_denied(exc), "budget_exceeded" if exc.is_budget else "rate_limited") from None
    except AdmissionUnavailableError:
        raise ctx.fail(
            GatewayError(503, "rate limiter unavailable", type="server_error"), "upstream_error"
        ) from None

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
    ) -> None:
        self.state = state
        self.team = team
        self.body = body
        self.record = record
        self.started = started

    # ------------------------------------------------------------------------------------ helpers
    def fail(self, err: GatewayError, status: str) -> GatewayError:
        self.record.status, self.record.http_status, self.record.error_message = (
            status,
            err.status,
            err.message,
        )
        self._finish()
        return err

    def _finish(self) -> None:
        self.record.latency_ms = int((time.monotonic() - self.started) * 1000)
        try:
            self.state.audit.enqueue(self.record)
        except Exception:  # the audit path must never break a request
            log.exception("audit enqueue failed")

    def _cost(self, target: Target, usage: MeteredUsage) -> Decimal:
        try:
            return self.state.pricing.cost(target, usage.prompt_tokens, usage.completion_tokens)
        except PricingNotFoundError:
            log.error("no pricing for %s/%s; billing 0", target.provider, target.model)
            return Decimal(0)

    async def _settle(self, resv: Reservation, target: Target | None, usage: MeteredUsage | None) -> Decimal:
        cost = Decimal(0) if target is None or usage is None else self._cost(target, usage)
        tokens = 0 if usage is None else usage.total_tokens
        await self.state.admission.settle(resv, actual_tokens=tokens, actual_cost_micro=usd_to_micro(cost))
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
            self._finish()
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
        self._finish()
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
        return StreamingResponse(
            self._sse(routed, resv, meter, fallbacks), media_type="text/event-stream", headers=headers
        )

    async def _sse(
        self, routed: RoutedStream, resv: Reservation, meter: StreamMeter, fallbacks: int
    ) -> AsyncIterator[str]:
        wants_usage = self.body.wants_usage_in_stream()
        status, usage, error = "client_disconnect", None, None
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
            status, usage = "success", meter.final_usage()
            yield DONE
        except ProviderError as err:
            status, error = "partial_stream", err
            usage = meter.delivered_usage(err.partial_usage)
            if wants_usage:
                yield sse_data(self._usage_chunk(routed, last, usage))
            yield sse_data(self._error_chunk(routed, last, err))
            yield DONE
        finally:
            # Shielded: on client disconnect the task is being cancelled, but we must still close the
            # upstream, settle for what was delivered and write the audit record.
            with anyio.CancelScope(shield=True):
                await chunks.aclose()
                if usage is None:  # disconnect: bill only what the client received
                    usage = meter.delivered_usage(None)
                cost = await self._settle(resv, routed.target, usage)
                r = self.record
                r.status = status
                r.http_status = 200
                r.attempts, r.fallback_count, r.ttft_ms = routed.attempts, fallbacks, meter.ttft_ms
                r.error_message = None if error is None else str(error)[:500]
                self._apply_usage(routed.target, usage, cost)
                self._finish()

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

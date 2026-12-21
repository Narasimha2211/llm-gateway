"""Provider error taxonomy and classification.

Every failure from an upstream maps to exactly one ``ErrorClass``, which tells the router what to do:

  RETRYABLE  transient (429, 5xx, 529, timeouts, connection drops, malformed responses):
             back off and retry, then fall back to the next provider.
  FALLBACK   this provider cannot serve this request (our credentials, quota, unknown model,
             unsupported feature). Don't retry; try the next provider.
  CLIENT     the caller's request is wrong (400/413/422 ...). Return it as-is: no retry, no fallback.

``counts_for_breaker`` is separate: it is True only for failures that say the *provider* is unhealthy for
everyone. Auth/quota failures count: every request will fail until an operator fixes them, so tripping
the breaker removes that latency from all requests. A missing model or an unsupported feature does not count.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from email.utils import parsedate_to_datetime
from enum import StrEnum
from typing import Any, ClassVar

import httpx

from gateway.schemas.openai import Usage


class ErrorClass(StrEnum):
    RETRYABLE = "retryable"
    FALLBACK = "fallback"
    CLIENT = "client"


class ProviderError(Exception):
    error_class: ClassVar[ErrorClass] = ErrorClass.RETRYABLE
    counts_for_breaker: ClassVar[bool] = True
    kind: ClassVar[str] = "provider_error"  # bounded metric label

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        retry_after_s: float | None = None,
        partial_usage: Usage | None = None,
    ) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.message = message
        self.status_code = status_code
        self.code = code
        self.retry_after_s = retry_after_s
        # Usage the provider had already reported before failing (e.g. Anthropic's input tokens).
        self.partial_usage = partial_usage

    @property
    def retryable(self) -> bool:
        return self.error_class is ErrorClass.RETRYABLE


# --- RETRYABLE ---------------------------------------------------------------------------------------
class ProviderRateLimitError(ProviderError):
    kind = "rate_limited"


class ProviderUnavailableError(ProviderError):
    kind = "unavailable"


class ProviderTimeoutError(ProviderError):
    kind = "timeout"


class ProviderConnectionError(ProviderError):
    kind = "connection"


class ProviderResponseError(ProviderError):
    """Malformed body, invalid stream framing or a truncated stream."""

    kind = "bad_response"


# --- FALLBACK ----------------------------------------------------------------------------------------
class ProviderAuthError(ProviderError):
    error_class = ErrorClass.FALLBACK
    kind = "auth"


class ProviderQuotaError(ProviderError):
    error_class = ErrorClass.FALLBACK
    kind = "quota"


class ModelNotFoundError(ProviderError):
    error_class = ErrorClass.FALLBACK
    counts_for_breaker = False
    kind = "model_not_found"


class UnsupportedRequestError(ProviderError):
    """The request uses a feature this provider can't honour; skipping beats silently dropping it."""

    error_class = ErrorClass.FALLBACK
    counts_for_breaker = False
    kind = "unsupported"


# --- CLIENT ------------------------------------------------------------------------------------------
class ClientRequestError(ProviderError):
    error_class = ErrorClass.CLIENT
    counts_for_breaker = False
    kind = "client_error"


# ------------------------------------------------------------------------------------- classification

_QUOTA_CODES = frozenset({"insufficient_quota", "billing_hard_limit_reached", "billing_not_active"})
_UNAVAILABLE_STATUSES = frozenset({500, 502, 503, 504, 529})
_STREAM_ERROR_TYPES: dict[str, type[ProviderError]] = {
    "rate_limit_error": ProviderRateLimitError,
    "rate_limit_exceeded": ProviderRateLimitError,
    "overloaded_error": ProviderUnavailableError,
    "api_error": ProviderUnavailableError,
    "server_error": ProviderUnavailableError,
    "timeout_error": ProviderTimeoutError,
    "authentication_error": ProviderAuthError,
    "permission_error": ProviderAuthError,
    "not_found_error": ModelNotFoundError,
    "insufficient_quota": ProviderQuotaError,
}


def extract_error(body: bytes | str | Mapping[str, Any]) -> tuple[str, str | None]:
    """(message, code-or-type) from OpenAI ``{"error": {...}}``, Anthropic ``{"type": "error",
    "error": {...}}``, Ollama ``{"error": "..."}`` or a non-JSON body."""
    data: Any = body
    if isinstance(body, bytes | str):
        text = body.decode(errors="replace") if isinstance(body, bytes) else body
        try:
            data = json.loads(text)
        except ValueError:
            return (text.strip()[:500] or "empty response body"), None
    if isinstance(data, Mapping):
        err = data.get("error", data)
        if isinstance(err, str):
            return err[:500], None
        if isinstance(err, Mapping):
            msg = str(err.get("message") or err.get("detail") or "unknown error")[:500]
            code = err.get("code") or err.get("type")
            return msg, (str(code) if code else None)
    return str(data)[:500], None


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """Seconds to wait from ``retry-after-ms``, or ``retry-after`` given as seconds or an HTTP-date."""
    lower = {k.lower(): v for k, v in headers.items()}
    if (ms := lower.get("retry-after-ms")) is not None:
        try:
            return max(0.0, float(ms) / 1000)
        except ValueError:
            pass
    raw = lower.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        return max(0.0, parsedate_to_datetime(raw).timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def classify_http_error(
    provider: str, status: int, body: bytes | str, headers: Mapping[str, str] | None = None
) -> ProviderError:
    message, code = extract_error(body)
    kwargs: dict[str, Any] = {
        "status_code": status,
        "code": code,
        "retry_after_s": parse_retry_after(headers or {}),
    }
    cls: type[ProviderError]
    if status == 429:
        cls = ProviderQuotaError if code in _QUOTA_CODES else ProviderRateLimitError
    elif status in (401, 403):
        cls = ProviderAuthError
    elif status == 402:
        cls = ProviderQuotaError
    elif status == 404:
        cls = ModelNotFoundError
    elif status == 408:
        cls = ProviderTimeoutError
    elif status in _UNAVAILABLE_STATUSES or status >= 500 or code == "overloaded_error":
        cls = ProviderUnavailableError
    else:  # 400, 409, 413, 422, other 4xx
        cls = ClientRequestError
    return cls(provider, message, **kwargs)


def classify_stream_error(
    provider: str, error: Mapping[str, Any] | str, partial_usage: Usage | None = None
) -> ProviderError:
    """An error event received *inside* a 200 stream. Defaults to provider-side (retryable)."""
    message, code = extract_error({"error": error})
    cls = _STREAM_ERROR_TYPES.get(code or "", ProviderUnavailableError)
    return cls(provider, message, code=code, partial_usage=partial_usage)


def from_transport_error(provider: str, exc: httpx.TransportError) -> ProviderError:
    if isinstance(exc, httpx.TimeoutException):
        return ProviderTimeoutError(provider, f"timeout: {type(exc).__name__}")
    return ProviderConnectionError(
        provider, f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    )

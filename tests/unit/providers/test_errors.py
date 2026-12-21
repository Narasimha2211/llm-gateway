from __future__ import annotations

import json
import time
from email.utils import formatdate

import httpx
import pytest

from gateway.providers.errors import (
    ClientRequestError,
    ErrorClass,
    ModelNotFoundError,
    ProviderAuthError,
    ProviderConnectionError,
    ProviderError,
    ProviderQuotaError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    classify_http_error,
    classify_stream_error,
    extract_error,
    from_transport_error,
    parse_retry_after,
)
from gateway.schemas.openai import Usage


@pytest.mark.parametrize(
    ("status", "cls", "error_class", "breaker"),
    [
        (400, ClientRequestError, ErrorClass.CLIENT, False),
        (409, ClientRequestError, ErrorClass.CLIENT, False),
        (413, ClientRequestError, ErrorClass.CLIENT, False),
        (422, ClientRequestError, ErrorClass.CLIENT, False),
        (401, ProviderAuthError, ErrorClass.FALLBACK, True),
        (403, ProviderAuthError, ErrorClass.FALLBACK, True),
        (402, ProviderQuotaError, ErrorClass.FALLBACK, True),
        (404, ModelNotFoundError, ErrorClass.FALLBACK, False),
        (408, ProviderTimeoutError, ErrorClass.RETRYABLE, True),
        (429, ProviderRateLimitError, ErrorClass.RETRYABLE, True),
        (500, ProviderUnavailableError, ErrorClass.RETRYABLE, True),
        (502, ProviderUnavailableError, ErrorClass.RETRYABLE, True),
        (503, ProviderUnavailableError, ErrorClass.RETRYABLE, True),
        (504, ProviderUnavailableError, ErrorClass.RETRYABLE, True),
        (529, ProviderUnavailableError, ErrorClass.RETRYABLE, True),  # Anthropic overloaded
        (599, ProviderUnavailableError, ErrorClass.RETRYABLE, True),
    ],
)
def test_status_classification(
    status: int, cls: type[ProviderError], error_class: ErrorClass, breaker: bool
) -> None:
    err = classify_http_error("p", status, b'{"error": {"message": "nope"}}')
    assert type(err) is cls
    assert err.error_class is error_class
    assert err.counts_for_breaker is breaker
    assert err.retryable is (error_class is ErrorClass.RETRYABLE)
    assert err.status_code == status and err.message == "nope"


def test_openai_insufficient_quota_429_is_not_retried() -> None:
    body = json.dumps(
        {"error": {"message": "quota", "type": "insufficient_quota", "code": "insufficient_quota"}}
    )
    err = classify_http_error("openai", 429, body)
    assert isinstance(err, ProviderQuotaError)
    assert err.error_class is ErrorClass.FALLBACK


def test_retry_after_is_attached() -> None:
    err = classify_http_error("p", 429, b"{}", {"Retry-After": "7"})
    assert err.retry_after_s == 7


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            {"error": {"message": "bad model", "type": "invalid_request_error", "code": "model_not_found"}},
            ("bad model", "model_not_found"),
        ),
        (
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
            ("Overloaded", "overloaded_error"),
        ),
        ({"error": "model 'llama9' not found"}, ("model 'llama9' not found", None)),
    ],
)
def test_extract_error_formats(body: dict[str, object], expected: tuple[str, str | None]) -> None:
    assert extract_error(json.dumps(body).encode()) == expected


def test_extract_error_non_json_and_empty() -> None:
    assert extract_error(b"<html>Bad Gateway</html>") == ("<html>Bad Gateway</html>", None)
    assert extract_error(b"") == ("empty response body", None)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({}, None),
        ({"retry-after": "3"}, 3.0),
        ({"Retry-After": "1.5"}, 1.5),
        ({"retry-after-ms": "250", "retry-after": "9"}, 0.25),  # ms wins
        ({"retry-after": "garbage"}, None),
        ({"retry-after": "-4"}, 0.0),
    ],
)
def test_parse_retry_after(headers: dict[str, str], expected: float | None) -> None:
    assert parse_retry_after(headers) == expected


def test_parse_retry_after_http_date() -> None:
    value = parse_retry_after({"retry-after": formatdate(time.time() + 30, usegmt=True)})
    assert value is not None and 25 < value <= 30


@pytest.mark.parametrize(
    ("error", "cls"),
    [
        ({"type": "overloaded_error", "message": "x"}, ProviderUnavailableError),
        ({"type": "rate_limit_error", "message": "x"}, ProviderRateLimitError),
        ({"type": "server_error", "message": "x"}, ProviderUnavailableError),
        ({"type": "something_new", "message": "x"}, ProviderUnavailableError),
        ("plain string error", ProviderUnavailableError),
    ],
)
def test_stream_error_classification(error: dict[str, str] | str, cls: type[ProviderError]) -> None:
    partial = Usage.of(10, 2)
    err = classify_stream_error("p", error, partial)
    assert type(err) is cls
    assert err.partial_usage is partial


def test_transport_errors() -> None:
    assert isinstance(from_transport_error("p", httpx.ReadTimeout("t")), ProviderTimeoutError)
    assert isinstance(from_transport_error("p", httpx.ConnectTimeout("t")), ProviderTimeoutError)
    assert isinstance(from_transport_error("p", httpx.ConnectError("refused")), ProviderConnectionError)
    assert isinstance(from_transport_error("p", httpx.RemoteProtocolError("eof")), ProviderConnectionError)

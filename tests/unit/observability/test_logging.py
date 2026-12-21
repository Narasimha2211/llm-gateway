from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator

import pytest
import structlog
from opentelemetry import trace

from gateway.observability.logging import bind_request, build_formatter
from tests.fakes import completion

from ..api.conftest import KEY, Gateway


@pytest.fixture
def json_logs() -> Iterator[io.StringIO]:
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(build_formatter(json=True))
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    yield buf
    root.removeHandler(handler)
    root.setLevel(old_level)
    structlog.contextvars.clear_contextvars()


def lines(buf: io.StringIO) -> list[dict[str, object]]:
    return [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]


def test_json_line_carries_active_span_ids_and_bound_fields(json_logs: io.StringIO) -> None:
    bind_request(request_id="req_1", team="red")
    with trace.get_tracer("t").start_as_current_span("s") as span:
        logging.getLogger("gateway.test").info("hello %s", "world", extra={"tokens": 3})
    (line,) = lines(json_logs)
    ctx = span.get_span_context()
    assert line["event"] == "hello world"
    assert line["level"] == "info" and line["logger"] == "gateway.test"
    assert line["request_id"] == "req_1" and line["team"] == "red" and line["tokens"] == 3
    assert line["trace_id"] == format(ctx.trace_id, "032x")
    assert line["span_id"] == format(ctx.span_id, "016x")
    assert "timestamp" in line


async def test_request_completed_line_correlates_and_never_contains_key(
    gw: Gateway, json_logs: io.StringIO
) -> None:
    gw.providers["openai"].complete_script = [completion(prompt=3, completion_tokens=2)]
    r = await gw.chat()

    done = [ln for ln in lines(json_logs) if ln["event"] == "request completed"]
    assert len(done) == 1
    line = done[0]
    assert line["request_id"] == r.headers["x-request-id"]
    assert line["trace_id"] == r.headers["x-trace-id"]
    assert (line["status"], line["provider"], line["prompt_tokens"], line["completion_tokens"]) == (
        "success",
        "openai",
        3,
        2,
    )
    assert isinstance(line["cost_usd"], str)
    assert KEY not in json_logs.getvalue()


def test_configure_logging_keeps_disabled_access_log_off(monkeypatch: pytest.MonkeyPatch) -> None:
    from gateway.observability.logging import configure_logging

    access, error = logging.getLogger("uvicorn.access"), logging.getLogger("uvicorn.error")
    root = logging.getLogger()
    saved = (
        root.handlers[:],
        root.level,
        access.handlers[:],
        access.propagate,
        error.handlers[:],
        error.propagate,
    )
    try:
        access.handlers, access.propagate = [], False  # what `uvicorn --no-access-log` does
        error.handlers, error.propagate = [logging.NullHandler()], False
        configure_logging("INFO")
        assert access.propagate is False  # stays off
        assert error.handlers == [] and error.propagate is True  # rerouted through our JSON handler
        assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING
    finally:
        root.handlers, root.level = saved[0], saved[1]
        access.handlers, access.propagate, error.handlers, error.propagate = (
            saved[2],
            saved[3],
            saved[4],
            saved[5],
        )

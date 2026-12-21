from __future__ import annotations

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from gateway.providers.errors import ProviderUnavailableError
from gateway.schemas.openai import Usage
from tests.fakes import completion, stream_script

from ..api.conftest import Gateway
from .conftest import by_name, is_descendant, root_of

TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


async def test_fallback_request_span_tree(gw: Gateway, spans: InMemorySpanExporter) -> None:
    gw.providers["openai"].complete_script = [ProviderUnavailableError("openai", "down", status_code=503)]
    gw.providers["anthropic"].complete_script = [completion(model="claude-x", prompt=10, completion_tokens=5)]

    r = await gw.chat(temperature=0.2, max_tokens=50)

    done = spans.get_finished_spans()
    root = root_of(done)
    assert root.kind is SpanKind.SERVER and root.name.startswith("POST")
    trace_id = root.context.trace_id
    assert r.headers["x-trace-id"] == format(trace_id, "032x")
    assert all(s.context.trace_id == trace_id for s in done)

    a = root.attributes or {}
    assert a["gen_ai.request.model"] == "gpt-4o"
    assert a["gen_ai.provider.name"] == "anthropic"
    assert a["gen_ai.usage.input_tokens"] == 10 and a["gen_ai.usage.output_tokens"] == 5
    assert a["gateway.fallbacks"] == 1 and a["gateway.status"] == "success"
    assert isinstance(a["gateway.cost_usd"], str)  # money never as float

    attempts = by_name(done, "chat ")
    assert [(s.attributes or {})["gen_ai.provider.name"] for s in attempts] == ["openai"] * 3 + ["anthropic"]
    for s in attempts:
        assert s.kind is SpanKind.CLIENT and is_descendant(s, root, done)
        assert (s.attributes or {})["gen_ai.operation.name"] == "chat"
        assert (s.attributes or {})["gen_ai.request.temperature"] == 0.2
        assert (s.attributes or {})["gen_ai.request.max_tokens"] == 50
    failed, ok = attempts[0], attempts[-1]
    assert failed.status.status_code is StatusCode.ERROR
    assert (failed.attributes or {})["error.type"] == "unavailable"
    assert (failed.attributes or {})["http.response.status_code"] == 503
    assert [(s.attributes or {})["gateway.retry_n"] for s in attempts[:3]] == [0, 1, 2]
    assert (ok.attributes or {})["gen_ai.response.model"] == "claude-x"
    assert (ok.attributes or {})["gen_ai.response.finish_reasons"] == ("stop",)

    assert by_name(done, "admission")[0].attributes["gateway.admission.result"] == "admitted"  # type: ignore[index]
    (settle,) = by_name(done, "settle")
    assert is_descendant(settle, root, done)


async def test_incoming_traceparent_is_continued(gw: Gateway, spans: InMemorySpanExporter) -> None:
    gw.providers["openai"].complete_script = [completion()]
    await gw.client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        headers=gw.auth() | {"traceparent": TRACEPARENT},
    )
    root = root_of(spans.get_finished_spans())
    assert format(root.context.trace_id, "032x") == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert root.parent is not None and format(root.parent.span_id, "016x") == "00f067aa0ba902b7"


async def test_stream_root_span_ends_with_stream_and_marks_mid_stream_error(
    gw: Gateway, spans: InMemorySpanExporter
) -> None:
    crash = ProviderUnavailableError("openai", "reset", partial_usage=Usage.of(7, 0))
    gw.providers["openai"].stream_scripts = [stream_script(["a", "b"], fail_after=crash)]

    await gw.chat(stream=True)

    done = spans.get_finished_spans()
    root = root_of(done)
    assert root.status.status_code is StatusCode.ERROR
    assert (root.attributes or {})["gateway.status"] == "partial_stream"
    assert [e.name for e in root.events] == ["mid_stream_error"]
    (settle,) = by_name(done, "settle")
    assert is_descendant(settle, root, done)
    assert root.end_time is not None and settle.end_time is not None and root.end_time >= settle.end_time


async def test_rejected_request_still_traced(gw: Gateway, spans: InMemorySpanExporter) -> None:
    await gw.chat(model="nope")
    root = root_of(spans.get_finished_spans())
    assert (root.attributes or {})["http.response.status_code"] == 404
    assert root.status.status_code is not StatusCode.ERROR  # 4xx is the client's problem, not ours

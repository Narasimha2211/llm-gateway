"""OpenTelemetry tracing with GenAI semantic-convention attributes.

Spans:
  ``POST /v1/chat/completions`` (SERVER, root, ended when the last byte is sent)
    ├── ``admission``
    ├── ``chat <model>`` (CLIENT) per provider attempt (``gen_ai.*`` attributes)
    └── ``settle``

Traces are always created, so logs carry a ``trace_id`` for correlation even without a collector. They
are exported over OTLP/HTTP only when ``GW_OTEL_EXPORTER_OTLP_ENDPOINT`` is set.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from gateway import __version__
from gateway.settings import Settings

log = logging.getLogger(__name__)

TRACER_NAME = "gateway"
_propagator = TraceContextTextMapPropagator()

# GenAI semantic conventions. Both provider attributes are set: `gen_ai.provider.name` is current,
# `gen_ai.system` is what older backends still index.
OPERATION = "gen_ai.operation.name"
PROVIDER = "gen_ai.provider.name"
SYSTEM = "gen_ai.system"
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
RESPONSE_ID = "gen_ai.response.id"
MAX_TOKENS = "gen_ai.request.max_tokens"
TEMPERATURE = "gen_ai.request.temperature"
TOP_P = "gen_ai.request.top_p"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
FINISH_REASONS = "gen_ai.response.finish_reasons"
ERROR_TYPE = "error.type"


def configure_tracing(settings: Settings) -> TracerProvider | None:
    """Install the global tracer provider (once per process)."""
    if isinstance(trace.get_tracer_provider(), TracerProvider):
        return None  # already configured (tests, or a second app in-process)
    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.otel_service_name, "service.version": __version__})
    )
    if settings.otel_exporter_otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        endpoint = settings.otel_exporter_otlp_endpoint.rstrip("/") + "/v1/traces"
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        log.info("exporting traces to %s", endpoint)
    trace.set_tracer_provider(provider)
    return provider


def tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME, __version__)


def extract_context(headers: Mapping[str, str]) -> Any:
    """Continue an incoming W3C ``traceparent``, if the client sent one."""
    return _propagator.extract(carrier=dict(headers))


def set_attrs(span: Span, attrs: Mapping[str, Any]) -> None:
    for k, v in attrs.items():
        if v is not None:
            span.set_attribute(k, v)


def record_error(span: Span, error_type: str, message: str) -> None:
    span.set_attribute(ERROR_TYPE, error_type)
    span.set_status(Status(StatusCode.ERROR, message[:200]))


def trace_ids(span: Span | None = None) -> tuple[str, str] | None:
    ctx = (span or trace.get_current_span()).get_span_context()
    if not ctx.is_valid:
        return None
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")

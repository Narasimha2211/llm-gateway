from __future__ import annotations

from collections.abc import Iterator

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tests.unit.api.conftest import gw  # noqa: F401  (re-export the app fixture)

_EXPORTER = InMemorySpanExporter()


def _install() -> None:
    # The global provider can be set once per process; install ours unless a real one already exists.
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        current.add_span_processor(SimpleSpanProcessor(_EXPORTER))
        return
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))
    trace.set_tracer_provider(provider)


_install()


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    _EXPORTER.clear()
    yield _EXPORTER
    _EXPORTER.clear()


def by_name(finished: tuple[ReadableSpan, ...], prefix: str) -> list[ReadableSpan]:
    return [s for s in finished if s.name.startswith(prefix)]


def root_of(finished: tuple[ReadableSpan, ...]) -> ReadableSpan:
    (root,) = [s for s in finished if s.parent is None or s.parent.is_remote]
    return root


def is_descendant(span: ReadableSpan, ancestor: ReadableSpan, finished: tuple[ReadableSpan, ...]) -> bool:
    ids = {s.context.span_id: s for s in finished}
    cur = span
    while cur.parent is not None:
        if cur.parent.span_id == ancestor.context.span_id:
            return True
        nxt = ids.get(cur.parent.span_id)
        if nxt is None:
            return False
        cur = nxt
    return False

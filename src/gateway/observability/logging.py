"""Structured JSON logs (one object per line) with ``trace_id`` / ``span_id`` from the active OTel span.

Standard ``logging`` calls throughout the codebase, and uvicorn's own loggers, are routed through
structlog's ``ProcessorFormatter``. Per-request fields (``request_id``, ``team``) are bound with
``structlog.contextvars`` and appear on every line logged while serving that request.
"""

from __future__ import annotations

import logging
from typing import Any

import structlog
from structlog.typing import EventDict, WrappedLogger

from gateway.observability.tracing import trace_ids


def add_trace_context(_: WrappedLogger, __: str, event_dict: EventDict) -> EventDict:
    ids = trace_ids()
    if ids is not None:
        event_dict.setdefault("trace_id", ids[0])
        event_dict.setdefault("span_id", ids[1])
    return event_dict


def drop_color_message(_: WrappedLogger, __: str, event_dict: EventDict) -> EventDict:
    event_dict.pop("color_message", None)  # uvicorn's ANSI-colored duplicate of the message
    return event_dict


def _processors() -> list[Any]:
    return [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        add_trace_context,
        structlog.stdlib.ExtraAdder(),
        drop_color_message,
    ]


def build_formatter(json: bool = True) -> logging.Formatter:
    renderer: Any = structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer()
    return structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=_processors(),
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.format_exc_info,
            renderer,
        ],
    )


def configure_logging(level: str = "INFO", *, json: bool = True) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(build_formatter(json))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    # uvicorn installs its own handlers; route them through ours instead. A logger uvicorn left without
    # handlers (``--no-access-log`` empties uvicorn.access and stops propagation) stays off.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        if lg.handlers:
            lg.handlers = []
            lg.propagate = True
    # httpx/httpcore log every upstream call at INFO: noise, and measurable CPU at high RPS. The gateway's
    # own "request completed" line already records provider, status and latency.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(max(logging.WARNING, root.level))
    structlog.configure(
        processors=[*_processors(), structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


def bind_request(**fields: Any) -> None:
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(**fields)

"""Audit sink interface. ``enqueue`` must never block or raise on the request path.

Phase 5 adds the batched Postgres writer behind this same interface.
"""

from __future__ import annotations

from typing import Protocol

from gateway.schemas.internal import RequestRecord


class AuditSink(Protocol):
    def enqueue(self, record: RequestRecord) -> None: ...


class NullAuditSink:
    def enqueue(self, record: RequestRecord) -> None:
        return None


class MemoryAuditSink:
    """For tests and local debugging."""

    def __init__(self) -> None:
        self.records: list[RequestRecord] = []

    def enqueue(self, record: RequestRecord) -> None:
        self.records.append(record)

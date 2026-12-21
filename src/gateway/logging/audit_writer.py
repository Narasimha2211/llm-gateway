"""Request audit trail. ``enqueue`` never blocks or raises on the request path.

``AuditWriter`` puts records into a bounded ``asyncio.Queue``. A background task pulls batches (up to
``batch_size`` records, or whatever arrived within ``flush_interval_s`` of the first one) and hands
each batch to a ``BatchStore``. ``PostgresAuditStore`` writes a batch in one transaction:

  * ``request_logs``     one row per request (partitioned by month)
  * ``team_spend_daily`` per (team, UTC day) upsert: the durable spend that Redis budgets rehydrate from
  * ``api_keys``         ``last_used_at`` raised to the newest request per key

The batch is one transaction, so a retry after a failure can't double-count spend. Records are dropped
(and counted in ``llm_audit_dropped_total{reason}``) only on queue overflow, after a batch has failed
every retry, or when shutdown outlasts its drain timeout.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
from collections import defaultdict
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Protocol, cast

from sqlalchemy import Table, bindparam, func, insert, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.sql.elements import BindParameter

from gateway.db.models import ApiKey, RequestLog, TeamSpendDaily
from gateway.observability.metrics import Metrics
from gateway.schemas.internal import RequestRecord

log = logging.getLogger(__name__)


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


class BatchStore(Protocol):
    async def write(self, batch: list[RequestRecord]) -> None: ...


class AuditWriter:
    def __init__(
        self,
        store: BatchStore,
        metrics: Metrics,
        *,
        max_queue: int = 10_000,
        batch_size: int = 200,
        flush_interval_s: float = 1.0,
        max_retries: int = 3,
        retry_base_s: float = 0.5,
        shutdown_timeout_s: float = 10.0,
    ) -> None:
        self._store = store
        self._metrics = metrics
        # ``None`` is a wake-up sentinel put by ``stop`` so a collector waiting on an idle queue
        # drains immediately instead of sitting out its flush interval.
        self._queue: asyncio.Queue[RequestRecord | None] = asyncio.Queue(maxsize=max_queue)
        self._batch_size = batch_size
        self._flush_interval_s = flush_interval_s
        self._max_retries = max_retries
        self._retry_base_s = retry_base_s
        self._shutdown_timeout_s = shutdown_timeout_s
        self._task: asyncio.Task[None] | None = None
        self._closing = False
        metrics.audit_queue_depth.set_function(self._queue.qsize)

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    # ------------------------------------------------------------------------------- request path
    def enqueue(self, record: RequestRecord) -> None:
        if self._closing:
            self._drop("shutdown")
            return
        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            self._drop("queue_full")

    def _drop(self, reason: str, n: int = 1) -> None:
        self._metrics.audit_dropped.labels(reason).inc(n)

    # -------------------------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="audit-writer")

    async def stop(self) -> None:
        """Stop accepting records, flush what's queued (bounded by ``shutdown_timeout_s``)."""
        self._closing = True
        if self._task is None:
            return
        with contextlib.suppress(asyncio.QueueFull):  # full queue: the collector isn't waiting anyway
            self._queue.put_nowait(None)
        try:
            await asyncio.wait_for(asyncio.shield(self._task), self._shutdown_timeout_s)
        except TimeoutError:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            if lost := sum(1 for r in self._drain_nowait() if r is not None):
                log.error("audit drain timed out; dropping %d records", lost)
                self._drop("shutdown", lost)
        finally:
            self._task = None

    def _drain_nowait(self) -> list[RequestRecord | None]:
        out: list[RequestRecord | None] = []
        while True:
            try:
                out.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                return out

    # ------------------------------------------------------------------------------------ worker
    async def _run(self) -> None:
        while not (self._closing and self._queue.empty()):
            try:
                batch = await self._collect()
                if batch:
                    await self._write(batch)
            except asyncio.CancelledError:
                raise
            except Exception:  # keep the writer alive whatever happens
                log.exception("audit writer loop error")

    async def _collect(self) -> list[RequestRecord]:
        loop = asyncio.get_running_loop()
        batch: list[RequestRecord] = []
        flush_at: float | None = None
        while len(batch) < self._batch_size:
            if self._closing:  # draining: take what's there without waiting
                try:
                    item = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if item is not None:
                    batch.append(item)
                continue
            timeout = self._flush_interval_s if flush_at is None else flush_at - loop.time()
            if timeout <= 0:
                break
            try:
                got = await asyncio.wait_for(self._queue.get(), timeout)
            except TimeoutError:
                if batch or self._closing:
                    break
                continue  # idle: keep waiting for the first record
            if got is None:  # stop() woke us: switch to draining
                continue
            batch.append(got)
            if flush_at is None:
                flush_at = loop.time() + self._flush_interval_s
        return batch

    async def _write(self, batch: list[RequestRecord]) -> None:
        for attempt in range(self._max_retries):
            try:
                await self._store.write(batch)
            except Exception as exc:
                log.warning("audit batch write failed (attempt %d): %s", attempt + 1, exc)
                if attempt + 1 < self._max_retries:
                    # Full jitter, capped; don't hold shutdown hostage to a long backoff.
                    cap = self._retry_base_s * 2**attempt
                    await asyncio.sleep(random.uniform(0, cap if not self._closing else 0.05))  # noqa: S311
            else:
                self._metrics.audit_written.inc(len(batch))
                return
        log.error("audit batch of %d records dropped after %d attempts", len(batch), self._max_retries)
        self._drop("write_failed", len(batch))


# ------------------------------------------------------------------------------------- Postgres
def _row(r: RequestRecord) -> dict[str, Any]:
    return {
        "id": r.id,
        "created_at": r.created_at,
        "request_id": r.request_id,
        "team_id": r.team_id,
        "api_key_id": r.api_key_id,
        "requested_model": r.requested_model,
        "served_provider": r.served_provider,
        "served_model": r.served_model,
        "is_stream": r.is_stream,
        "status": r.status,
        "http_status": r.http_status,
        "attempts": [a.to_dict() for a in r.attempts],
        "fallback_count": r.fallback_count,
        "prompt_tokens": r.prompt_tokens,
        "completion_tokens": r.completion_tokens,
        "usage_source": r.usage_source,
        "cost_usd": r.cost_usd,
        "ttft_ms": r.ttft_ms,
        "latency_ms": r.latency_ms,
        "error_message": r.error_message,
    }


def spend_rollup(batch: list[RequestRecord]) -> list[dict[str, Any]]:
    """Aggregate billed records per (team, UTC day). UTC matches the Redis budget key's day."""
    acc: dict[tuple[Any, date], dict[str, Any]] = defaultdict(
        lambda: {"cost_usd": Decimal(0), "prompt_tokens": 0, "completion_tokens": 0, "request_count": 0}
    )
    for r in batch:
        if r.cost_usd is None:  # never billed (rejected or failed before admission settled to 0)
            continue
        a = acc[(r.team_id, r.created_at.date())]
        a["cost_usd"] += r.cost_usd
        a["prompt_tokens"] += r.prompt_tokens or 0
        a["completion_tokens"] += r.completion_tokens or 0
        a["request_count"] += 1
    return [{"team_id": t, "day": d, **v} for (t, d), v in acc.items()]


def newest_use(batch: list[RequestRecord]) -> list[dict[str, Any]]:
    latest: dict[Any, datetime] = {}
    for r in batch:
        if r.api_key_id not in latest or r.created_at > latest[r.api_key_id]:
            latest[r.api_key_id] = r.created_at
    return [{"b_id": k, "b_ts": ts} for k, ts in latest.items()]


class PostgresAuditStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = session_factory

    async def write(self, batch: list[RequestRecord]) -> None:
        async with self._sessions() as session, session.begin():
            await session.execute(insert(RequestLog), [_row(r) for r in batch])

            if spend := spend_rollup(batch):
                stmt = pg_insert(TeamSpendDaily)
                ex = stmt.excluded
                t = TeamSpendDaily.__table__.c
                await session.execute(
                    stmt.on_conflict_do_update(
                        index_elements=[t.team_id, t.day],
                        set_={
                            "cost_usd": t.cost_usd + ex.cost_usd,
                            "prompt_tokens": t.prompt_tokens + ex.prompt_tokens,
                            "completion_tokens": t.completion_tokens + ex.completion_tokens,
                            "request_count": t.request_count + ex.request_count,
                        },
                    ),
                    spend,
                )

            keys = cast(Table, ApiKey.__table__)
            ts: BindParameter[datetime] = bindparam("b_ts")
            await session.execute(
                update(keys)
                .where(keys.c.id == bindparam("b_id"))
                .values(last_used_at=func.greatest(func.coalesce(keys.c.last_used_at, ts), ts)),
                newest_use(batch),
            )

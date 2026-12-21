from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from gateway.logging.audit_writer import AuditWriter, newest_use, spend_rollup
from gateway.observability.metrics import Metrics
from gateway.schemas.internal import RequestRecord

TEAM, KEY = uuid.uuid4(), uuid.uuid4()


def rec(
    cost: str | None = "0.01",
    *,
    at: datetime | None = None,
    team: uuid.UUID = TEAM,
    key: uuid.UUID = KEY,
    p: int = 10,
    c: int = 5,
) -> RequestRecord:
    return RequestRecord(
        id=uuid.uuid4(),
        created_at=at or datetime.now(UTC),
        request_id="req",
        team_id=team,
        api_key_id=key,
        requested_model="gpt-4o",
        is_stream=False,
        prompt_tokens=p if cost else None,
        completion_tokens=c if cost else None,
        cost_usd=None if cost is None else Decimal(cost),
    )


class Store:
    def __init__(self, fail_times: int = 0, delay: float = 0) -> None:
        self.batches: list[list[RequestRecord]] = []
        self.fail_times = fail_times
        self.delay = delay
        self.calls = 0

    async def write(self, batch: list[RequestRecord]) -> None:
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.calls <= self.fail_times:
            raise OSError("db down")
        self.batches.append(list(batch))


def dropped(m: Metrics, reason: str) -> float:
    return m.audit_dropped.labels(reason)._value.get()


async def wait_for(cond: object, limit_s: float = 2.0) -> None:
    async with asyncio.timeout(limit_s):
        while not cond():  # type: ignore[operator]  # noqa: ASYNC110 (polling a test condition)
            await asyncio.sleep(0.005)


async def test_flushes_on_batch_size() -> None:
    store, m = Store(), Metrics()
    w = AuditWriter(store, m, batch_size=3, flush_interval_s=10)
    w.start()
    for _ in range(7):
        w.enqueue(rec())
    await wait_for(lambda: sum(map(len, store.batches)) >= 6)
    assert [len(b) for b in store.batches] == [3, 3]
    await w.stop()  # the 7th is drained on shutdown
    assert [len(b) for b in store.batches] == [3, 3, 1]
    assert m.audit_written._value.get() == 7


async def test_flushes_partial_batch_after_interval() -> None:
    store = Store()
    w = AuditWriter(store, Metrics(), batch_size=100, flush_interval_s=0.05)
    w.start()
    w.enqueue(rec())
    w.enqueue(rec())
    await wait_for(lambda: store.batches)
    assert len(store.batches[0]) == 2
    await w.stop()


async def test_enqueue_never_blocks_and_counts_overflow() -> None:
    m = Metrics()
    w = AuditWriter(Store(), m, max_queue=2)  # not started: nothing drains
    for _ in range(5):
        w.enqueue(rec())
    assert w.pending == 2
    assert dropped(m, "queue_full") == 3
    assert m.registry.get_sample_value("llm_audit_queue_depth") == 2


async def test_transient_failure_is_retried_once_committed() -> None:
    store, m = Store(fail_times=2), Metrics()
    w = AuditWriter(store, m, batch_size=1, flush_interval_s=0.01, retry_base_s=0.001)
    w.start()
    w.enqueue(rec())
    await wait_for(lambda: store.batches)
    await w.stop()
    assert store.calls == 3 and len(store.batches) == 1
    assert dropped(m, "write_failed") == 0


async def test_batch_dropped_after_exhausting_retries_and_writer_keeps_running() -> None:
    store, m = Store(fail_times=3), Metrics()
    w = AuditWriter(store, m, batch_size=2, flush_interval_s=0.01, max_retries=3, retry_base_s=0.001)
    w.start()
    w.enqueue(rec())
    w.enqueue(rec())
    await wait_for(lambda: dropped(m, "write_failed") == 2)
    w.enqueue(rec())  # DB is back
    await wait_for(lambda: store.batches)
    await w.stop()
    assert sum(map(len, store.batches)) == 1


async def test_stop_drains_everything_queued() -> None:
    store = Store()
    w = AuditWriter(store, Metrics(), batch_size=50, flush_interval_s=5)
    w.start()
    for _ in range(120):
        w.enqueue(rec())
    await w.stop()
    assert sum(map(len, store.batches)) == 120
    assert w.pending == 0


async def test_stop_timeout_drops_and_counts_the_rest() -> None:
    store, m = Store(delay=1.0), Metrics()
    w = AuditWriter(store, m, batch_size=1, flush_interval_s=0.01, shutdown_timeout_s=0.1)
    w.start()
    for _ in range(4):
        w.enqueue(rec())
    await asyncio.sleep(0.02)  # first record is in a (slow) write
    await w.stop()
    assert dropped(m, "shutdown") == 3
    w.enqueue(rec())  # after stop: refused, counted, no error
    assert dropped(m, "shutdown") == 4


def test_spend_rollup_aggregates_per_team_and_utc_day() -> None:
    other = uuid.uuid4()
    day1 = datetime(2026, 12, 20, 23, 59, tzinfo=UTC)
    day2 = day1 + timedelta(minutes=2)
    rows = spend_rollup(
        [
            rec("0.10", at=day1),
            rec("0.05", at=day1),
            rec("0.01", at=day2),
            rec("0.02", at=day1, team=other),
            rec(None, at=day1),  # unbilled: skipped
        ]
    )
    by = {(r["team_id"], r["day"]): r for r in rows}
    assert by[(TEAM, day1.date())]["cost_usd"] == Decimal("0.15")
    assert by[(TEAM, day1.date())]["request_count"] == 2
    assert by[(TEAM, day1.date())]["prompt_tokens"] == 20
    assert by[(TEAM, day2.date())]["cost_usd"] == Decimal("0.01")
    assert by[(other, day1.date())]["cost_usd"] == Decimal("0.02")
    assert len(rows) == 3


def test_newest_use_per_key() -> None:
    k2 = uuid.uuid4()
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    got = {
        r["b_id"]: r["b_ts"]
        for r in newest_use(
            [
                rec(at=t0),
                rec(at=t0 + timedelta(seconds=5)),
                rec(at=t0 - timedelta(seconds=5)),
                rec(key=k2, at=t0),
            ]
        )
    }
    assert got == {KEY: t0 + timedelta(seconds=5), k2: t0}


@pytest.mark.parametrize("n", [0, 1])
async def test_stop_without_start_or_traffic_is_fine(n: int) -> None:
    w = AuditWriter(Store(), Metrics())
    if n:
        w.start()
    await w.stop()

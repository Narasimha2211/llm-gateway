"""Async load generator for any OpenAI-compatible ``/v1/chat/completions`` endpoint.

    python scripts/loadtest.py --base-url http://127.0.0.1:8000/v1 --key sk-gw-... \\
        --concurrency 50 --duration 30 --stream-ratio 0.3

Closed loop: ``--concurrency`` workers each send their next request as soon as the previous one ends.
Workers are spread over ``--procs`` processes: a single Python event loop with one httpx pool stops
scaling at a few dozen concurrent connections (latency climbs, CPU stays low), which would make the
load generator the bottleneck instead of the system under test.
It reports throughput, latency and TTFT percentiles (streams: time to the first content chunk), status
codes, and served provider / fallback counts from the gateway's ``x-gateway-*`` headers.

``--reconcile`` then checks the gateway's books for the key's team. Use a fresh team per run so the
day's counters hold only this run. It checks that:
  * every request the gateway admitted has exactly one ``request_logs`` row;
  * the Redis daily budget counter == Σ ceil(row cost in µUSD);
  * Postgres ``team_spend_daily`` == Σ row cost (exact Decimal);
  * no reservation is left in Redis.
That needs ``--redis-url`` and ``--database-url`` (asyncpg SQLAlchemy URL).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import multiprocessing
import random
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from typing import Any

import httpx

PROMPTS = [
    "Summarise the plot of Hamlet in two sentences.",
    "Write a haiku about distributed systems.",
    "Explain token buckets to a new engineer.",
    "List three uses of Redis Lua scripts.",
]


@dataclass
class Result:
    status: int
    latency_s: float
    stream: bool
    ttft_s: float | None = None
    provider: str | None = None
    fallbacks: int = 0
    error: str | None = None


@dataclass
class Run:
    results: list[Result] = field(default_factory=list)
    started: float = 0.0
    ended: float = 0.0


def pct(values: list[float], p: float) -> float:
    if not values:
        return math.nan
    s = sorted(values)
    k = max(0, min(len(s) - 1, math.ceil(p / 100 * len(s)) - 1))
    return s[k]


def has_content(line: str) -> bool:
    """True for an SSE data line carrying a non-empty content delta (any JSON formatting)."""
    if not line.startswith("data: {"):
        return False
    try:
        choices = json.loads(line[6:]).get("choices") or []
    except ValueError:
        return False
    return any((c.get("delta") or {}).get("content") for c in choices)


async def one(client: httpx.AsyncClient, args: argparse.Namespace, rng: random.Random) -> Result:
    stream = rng.random() < args.stream_ratio
    body: dict[str, Any] = {
        "model": args.model,
        "messages": [{"role": "user", "content": rng.choice(PROMPTS)}],
        "max_tokens": args.max_tokens,
        "stream": stream,
    }
    t0 = time.perf_counter()
    try:
        if not stream:
            r = await client.post("/chat/completions", json=body)
            await r.aread()
            return Result(
                r.status_code,
                time.perf_counter() - t0,
                False,
                provider=r.headers.get("x-gateway-provider"),
                fallbacks=int(r.headers.get("x-gateway-fallbacks", 0)),
            )
        ttft = None
        async with client.stream("POST", "/chat/completions", json=body) as r:
            if r.status_code != 200:
                await r.aread()
            else:
                async for line in r.aiter_lines():
                    if ttft is None and has_content(line):
                        ttft = time.perf_counter() - t0
        return Result(
            r.status_code,
            time.perf_counter() - t0,
            True,
            ttft,
            r.headers.get("x-gateway-provider"),
            int(r.headers.get("x-gateway-fallbacks", 0)),
        )
    except httpx.HTTPError as exc:
        return Result(0, time.perf_counter() - t0, stream, error=type(exc).__name__)


async def run_load(args: argparse.Namespace, concurrency: int, seed: int, warmup: int) -> Run:
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    headers = {"Authorization": f"Bearer {args.key}"}
    run = Run()
    async with httpx.AsyncClient(
        base_url=args.base_url, headers=headers, limits=limits, timeout=httpx.Timeout(args.timeout)
    ) as client:
        if warmup:
            rngs = [random.Random(seed + i) for i in range(warmup)]  # noqa: S311 (load mix, not crypto)
            await asyncio.gather(*(one(client, args, r) for r in rngs))
        sent = 0
        stop_at = time.perf_counter() + args.duration if args.duration else math.inf

        async def worker(wid: int) -> None:
            nonlocal sent
            rng = random.Random(seed + wid)  # noqa: S311 (load mix, not crypto)
            while time.perf_counter() < stop_at and (args.requests is None or sent < args.requests):
                sent += 1
                run.results.append(await one(client, args, rng))

        run.started = time.perf_counter()
        await asyncio.gather(*(worker(i) for i in range(concurrency)))
        run.ended = time.perf_counter()
    return run


def _proc(job: tuple[argparse.Namespace, int, int, int]) -> Run:
    args, concurrency, seed, warmup = job
    return asyncio.run(run_load(args, concurrency, seed, warmup))


def run_all(args: argparse.Namespace) -> Run:
    """Split concurrency, request budget and warmup across processes; merge results."""
    procs = max(1, min(args.procs, args.concurrency))
    share = [args.concurrency // procs + (1 if i < args.concurrency % procs else 0) for i in range(procs)]
    if args.requests is not None:
        args.requests = math.ceil(args.requests / procs)
    warm = [args.warmup // procs + (1 if i < args.warmup % procs else 0) for i in range(procs)]
    jobs = [(args, c, args.seed + 1000 * i, w) for i, (c, w) in enumerate(zip(share, warm, strict=True))]
    if procs == 1:
        parts = [_proc(jobs[0])]
    else:
        with multiprocessing.get_context("spawn").Pool(procs) as pool:
            parts = pool.map(_proc, jobs)
    merged = Run([r for part in parts for r in part.results])
    # Wall-clock span across processes (perf_counter is system-wide monotonic on macOS/Linux).
    merged.started = min(part.started for part in parts)
    merged.ended = max(part.ended for part in parts)
    return merged


def summarise(run: Run, args: argparse.Namespace) -> dict[str, Any]:
    res = run.results
    ok = [r for r in res if r.status == 200]
    elapsed = run.ended - run.started

    def lat(rs: list[Result]) -> dict[str, float]:
        v = [r.latency_s * 1000 for r in rs]
        return {
            "n": len(v),
            "p50_ms": pct(v, 50),
            "p95_ms": pct(v, 95),
            "p99_ms": pct(v, 99),
            "mean_ms": statistics.fmean(v) if v else math.nan,
            "max_ms": max(v) if v else math.nan,
        }

    ttft = [r.ttft_s * 1000 for r in ok if r.ttft_s is not None]
    return {
        "label": args.label,
        "concurrency": args.concurrency,
        "procs": args.procs,
        "duration_s": round(elapsed, 2),
        "requests": len(res),
        "rps": round(len(res) / elapsed, 1) if elapsed else 0.0,
        "success_rps": round(len(ok) / elapsed, 1) if elapsed else 0.0,
        "status": dict(Counter(r.status for r in res)),
        "errors": dict(Counter(r.error for r in res if r.error)),
        "latency_all_ok": lat(ok),
        "latency_json": lat([r for r in ok if not r.stream]),
        "latency_stream_total": lat([r for r in ok if r.stream]),
        "ttft_stream": {
            "n": len(ttft),
            "p50_ms": pct(ttft, 50),
            "p95_ms": pct(ttft, 95),
            "p99_ms": pct(ttft, 99),
        },
        "served_by": dict(Counter(r.provider for r in ok)),
        "fallbacks": dict(Counter(r.fallbacks for r in ok)),
    }


# ------------------------------------------------------------------------------------ reconcile
async def reconcile(args: argparse.Namespace, run: Run) -> dict[str, Any]:
    from redis.asyncio import Redis
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    from gateway.redis_keys import team_keys

    engine = create_async_engine(args.database_url)
    redis = Redis.from_url(args.redis_url, decode_responses=True)
    try:
        async with engine.connect() as conn:
            team_id = await conn.scalar(
                text("select team_id from api_keys where key_hash = :h"),
                {"h": hashlib.sha256(args.key.encode()).digest()},
            )
            if team_id is None:
                raise SystemExit("key not found in api_keys")
        # 401/403/404 never reach admission or the audit log; everything else is admitted or rejected
        # by admission, and every one of those requests writes one audit row.
        expected_rows = sum(1 for r in run.results if r.status not in (0, 401)) + args.warmup
        rows: list[Any] = []
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            async with engine.connect() as conn:
                rows = list(
                    await conn.execute(
                        text("select cost_usd from request_logs where team_id = :t"), {"t": team_id}
                    )
                )
            if len(rows) >= expected_rows:
                break
            await asyncio.sleep(0.5)
        costs = [Decimal(r[0]) for r in rows if r[0] is not None]
        micro_expected = sum(int((c * 1_000_000).to_integral_value(rounding=ROUND_CEILING)) for c in costs)
        keys = team_keys(team_id, datetime.now(UTC))
        redis_day = int(await redis.get(keys.budget_day) or 0)
        async with engine.connect() as conn:
            rollup = await conn.scalar(
                text("select coalesce(sum(cost_usd), 0) from team_spend_daily where team_id = :t"),
                {"t": team_id},
            )
            requests_rollup = await conn.scalar(
                text("select coalesce(sum(request_count), 0) from team_spend_daily where team_id = :t"),
                {"t": team_id},
            )
        leftover = [k async for k in redis.scan_iter(f"gw:resv:{{{team_id}}}:*")]
        report = {
            "team_id": str(team_id),
            "audit_rows": len(rows),
            "audit_rows_expected": expected_rows,
            "billed_requests": len(costs),
            "rollup_request_count": int(requests_rollup),
            "postgres_sum_usd": str(sum(costs, Decimal(0))),
            "postgres_rollup_usd": str(Decimal(rollup)),
            "redis_day_micro": redis_day,
            "expected_redis_micro": micro_expected,
            "open_reservations": len(leftover),
        }
        report["exact"] = (
            report["audit_rows"] == expected_rows
            and redis_day == micro_expected
            and Decimal(rollup) == sum(costs, Decimal(0))
            and int(requests_rollup) == len(costs)
            and not leftover
        )
        return report
    finally:
        await redis.aclose()
        await engine.dispose()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--key", required=True)
    p.add_argument("--model", default="gpt-4o")
    p.add_argument("--concurrency", type=int, default=50)
    p.add_argument("--procs", type=int, default=4, help="client processes sharing the concurrency")
    p.add_argument("--duration", type=float, default=30.0, help="seconds (0 = use --requests)")
    p.add_argument("--requests", type=int, default=None)
    p.add_argument("--stream-ratio", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--label", default="run")
    p.add_argument("--json", help="also write the summary JSON here")
    p.add_argument("--reconcile", action="store_true")
    p.add_argument("--redis-url")
    p.add_argument("--database-url")
    args = p.parse_args()
    if args.reconcile and not (args.redis_url and args.database_url):
        p.error("--reconcile needs --redis-url and --database-url")

    run = run_all(args)
    summary = summarise(run, args)
    if args.reconcile:
        summary["reconciliation"] = asyncio.run(reconcile(args, run))
    out = json.dumps(summary, indent=2, default=str)
    print(out)
    if args.json:
        with open(args.json, "w") as f:
            f.write(out + "\n")
    if args.reconcile and not summary["reconciliation"]["exact"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

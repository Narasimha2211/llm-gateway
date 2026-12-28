# LLM Gateway

[![ci](https://github.com/Narasimha2211/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Narasimha2211/llm-gateway/actions/workflows/ci.yml)

An OpenAI-compatible gateway (`POST /v1/chat/completions`, JSON and SSE) that sits in front of
**OpenAI → Anthropic → Ollama**. It gives every team a virtual API key with RPM/TPM limits and
daily/monthly dollar budgets, and fails over between providers behind shared circuit breakers. Every
token and cent is tracked, including on streams that crash halfway.

Any OpenAI SDK works unchanged:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="sk-gw-...")
for chunk in client.chat.completions.create(
    model="gpt-4o", messages=[{"role": "user", "content": "hi"}], stream=True
):
    print(chunk.choices[0].delta.content or "", end="") if chunk.choices else None
```

## Architecture

```mermaid
flowchart LR
    C[Client<br/>OpenAI SDK] -->|Bearer sk-gw-…| G

    subgraph G[Gateway · FastAPI, async]
        A[Auth<br/>SHA-256 key → team] --> E[Estimate<br/>tokens + worst-case cost]
        E --> AD[admit.lua<br/>RPM · TPM · $day · $month]
        AD --> R[Router<br/>breaker · retry · fallback]
        R --> S[Response<br/>JSON / SSE + meter]
        S --> ST[settle.lua<br/>actual usage]
        ST --> Q[(audit queue)]
    end

    R -->|httpx| P1[OpenAI]
    R -->|httpx| P2[Anthropic]
    R -->|httpx| P3[Ollama]

    AD <--> RD[(Redis<br/>buckets · budgets ·<br/>breakers · auth cache)]
    R <--> RD
    Q -->|batched| PG[(Postgres<br/>teams · keys · pricing ·<br/>request_logs · spend)]
    PG -.->|rehydrate budgets| RD
    G -->|/metrics| PR[Prometheus] --> GF[Grafana]
    G -.->|OTLP| J[Jaeger / any OTel backend]
```

**Request lifecycle**
1. Authenticate the key: hashed lookup, cached in Redis for 60s, invalidated immediately on revoke.
2. Estimate the request's tokens and worst-case cost across its fallback chain.
3. Reserve that amount atomically in one Lua call covering RPM, TPM and both budgets. A rejection
   returns `429` with `Retry-After` for rate limits, or `402` for budgets.
4. Route the request through the fallback chain.
5. Settle actual usage at the price of the provider that served it.
6. Enqueue the audit record without blocking the response.

## What makes it interesting

| Problem | How it's handled |
|---|---|
| **Concurrent requests racing past a budget** | Admission reserves the estimate atomically (Lua, server clock, `{team}` hash tag), so in-flight requests already hold their spend. Settlement reconciles the estimate with actual usage exactly once, from every exit path. |
| **Provider outage** | A per-provider breaker (closed → open → half-open, with exponential re-open) lives in Redis and is shared by all replicas. An open provider is skipped with zero calls. Only health failures count: client 4xx errors never trip it. |
| **Retry storms** | Exponential backoff with full jitter, bounded by a per-request deadline. Upstream `Retry-After` is honoured, but a wait longer than the budget falls back immediately. Client 4xx errors are never retried. |
| **Streams that fail** | Chunks are held back until the first real token. Before that, any failure fails over invisibly, and a total failure is a real `503`, never a broken `200` stream. After it, the client gets an OpenAI-style error chunk and `[DONE]`, and is billed only for the tokens it actually received. |
| **Client disconnects mid-stream** | The upstream is cancelled at once, and the prompt plus the tokens delivered so far are settled. Cleanup is shielded from cancellation and also runs when the body was never started. |
| **Money precision** | `Decimal` in Python, integer micro-USD in Redis, `NUMERIC` in Postgres. There are no floats on the money path; the Prometheus export, which only displays values, is the one exception. |
| **Redis data loss** | Spend rolls up durably into `team_spend_daily`. On startup and every 5 minutes, `budget_sync.lua` raises Redis counters to the Postgres totals. It never lowers them, so in-flight reservations survive. |
| **Postgres slow or down** | The audit log uses a bounded queue and batched transactional writes with retries. Overflow is dropped and counted, never blocking a request. |

Full design notes are in [`CLAUDE.md`](CLAUDE.md), which lists the invariants, and in the module docstrings.

## Quick start (Docker)

```bash
cp .env.example .env            # set GW_ADMIN_TOKEN, GW_OPENAI_API_KEY, GW_ANTHROPIC_API_KEY
docker compose up -d --build    # gateway :8000 · Grafana :3000 · Prometheus :9090
docker compose run --rm gateway python scripts/seed.py   # prints a demo API key (shown once)

curl localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-gw-..." -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello"}]}' -i
```

The response headers show what happened: `x-gateway-provider`, `x-gateway-model`,
`x-gateway-fallbacks`, `x-ratelimit-remaining-requests` / `-tokens`, `x-request-id` and `x-trace-id`.

- **Local models:** `docker compose --profile ollama up -d`, then
  `docker compose exec ollama ollama pull llama3.1:8b`.
- **Traces:** `docker compose --profile tracing up -d`, set
  `GW_OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318`, then open http://localhost:16686.

### How to run and verify with Docker

The images are pinned: `postgres:17-alpine`, `redis:8-alpine`, `prom/prometheus:v3.5.0`,
`grafana/grafana:12.1.0`, `jaegertracing/jaeger:2.9.0`, and `ghcr.io/astral-sh/uv:0.11.3` for the
build stage. Ollama tracks `latest`. The test suite checks that the compose file, the provisioning
and the dashboard parse, and that the dashboard only queries metrics the gateway exports. The stack
itself was not started in this environment, so verify it once on your machine:

```bash
docker compose config --quiet && docker compose pull       # tags resolve, file is valid
docker compose up -d --build && docker compose ps          # migrate exits 0; others healthy/running
curl -s localhost:8000/readyz                              # {"status":"ready", ...}
docker compose run --rm gateway python scripts/seed.py     # prints an API key
curl -s localhost:8000/v1/models -H "Authorization: Bearer sk-gw-..."
curl -s localhost:9090/api/v1/targets | grep -o '"health":"[a-z]*"'   # "health":"up"
open http://localhost:3000                                 # dashboard fills in after a few requests
docker compose exec gateway id                             # uid=10001(gateway): not root
```

If a tag no longer resolves, bump it in `docker-compose.yml`; nothing depends on a specific minor
version.

### Managing teams and keys

```bash
A="Authorization: Bearer $GW_ADMIN_TOKEN"
curl -X POST localhost:8000/admin/teams -H "$A" -H 'content-type: application/json' \
  -d '{"name": "search", "rpm_limit": 120, "tpm_limit": 200000, "daily_budget_usd": "10.00",
       "allowed_models": ["gpt-4o-mini", "claude-sonnet"]}'
curl -X POST localhost:8000/admin/teams/<team_id>/keys -H "$A" -d '{}' -H 'content-type: application/json'
curl -X PATCH localhost:8000/admin/teams/<team_id> -H "$A" -H 'content-type: application/json' -d '{"rpm_limit": 30}'
curl -X DELETE localhost:8000/admin/keys/<key_id> -H "$A"          # revocation is immediate
curl localhost:8000/admin/teams/<team_id>/spend -H "$A"
```

Model aliases and their fallback chains are in [`config/routing.yaml`](config/routing.yaml). Prices
are in `model_pricing`, seeded from [`config/pricing.yaml`](config/pricing.yaml) and refreshed every
minute. A price update that would leave a routed model unpriced is rejected.

## Benchmarks

These numbers come from a real local run, not a projection. The setup was:
- an Apple M2 (8 cores, 8 GB) running uvicorn, the gateway, Redis 8 and Postgres 15, all local;
- the mock upstream from `scripts/mock_upstream.py`, adding 20 ms before the first byte and 2 ms
  between stream chunks;
- `scripts/loadtest.py` as the client, in closed loop with 5 client processes;
- tiktoken counting and JSON logging on, so this is not a stripped-down configuration.

Raw results are in [`benchmarks/2026-12-21/`](benchmarks/2026-12-21/).

| Scenario | RPS | p50 | p95 | p99 | Notes |
|---|---:|---:|---:|---:|---|
| Mock upstream directly, c=10 | 344 | 29.2 ms | 32.6 ms | 34.4 ms | baseline, no gateway |
| Gateway, 1 worker, c=10 | 341 | 28.8 ms | 34.2 ms | 37.0 ms | **overhead: p50 within noise, +1.6 ms p95, +2.5 ms p99** |
| Gateway, 1 worker, c=50 | 681 | 71.8 ms | 87.1 ms | 101.9 ms | one process is CPU-bound (≈1.4 ms CPU per request) |
| Gateway, 1 worker, c=50, 30% streaming | 483 | 60.2 ms | 222 ms | 246 ms | stream TTFT p50 65.7 / p95 79.0 / p99 102 ms |
| Gateway, **4 workers**, c=100 | **1,460** | 68.2 ms | 90.2 ms | 111.2 ms | 2.1× one worker: shared state lives in Redis/Postgres, not the process |
| OpenAI down, **breaker on** (default), c=50 | 667 | 73.7 ms | 82.2 ms | 104.0 ms | all served by Anthropic; **+1.9 ms p50** vs healthy |
| OpenAI down, breaker disabled, c=50 | 125 | 394 ms | 601 ms | 656 ms | every request pays 3 attempts plus jittered backoff |

The c=10 overhead rows are the median of 3 interleaved runs. c is the number of concurrent clients.

**What the failover rows show.** With the breaker, an OpenAI outage cost 25 failed attempts across
20,219 requests: 5 to open the breaker, plus one half-open probe every cooldown. The other 20,198
skipped OpenAI with zero calls and went straight to Anthropic. Without the breaker, every request
retried OpenAI 3 times, and throughput fell 5×.

**Accounting reconciled exactly in every run.** After each run, `loadtest.py --reconcile` checked
the books:
- every admitted request has exactly one `request_logs` row (for example, 20,470 of 20,470);
- the Redis daily budget counter equals Σ ⌈row cost⌉ in micro-USD (for example, 5,322,200 µUSD);
- the Postgres daily rollup equals Σ row cost to the last decimal ($5.32220000);
- no reservations are left in Redis.

**A bottleneck the benchmark found and fixed.** One `httpx.AsyncClient` collapses past a few dozen
concurrent requests in one event loop. At 50 concurrent requests it gave 200 RPS with a p50 of
165 ms, while CPU stayed low: it was lock contention in the connection pool, not CPU. Spreading the
same connections over several pooled clients gave 1,780 RPS at a p50 of 27 ms on the same
micro-benchmark. Each provider now uses `GW_UPSTREAM_POOL_SHARDS` (default 8) clients round-robin,
which took the gateway from 268 to 681 RPS at c=50 (p99 from 731 to 102 ms). For the same reason,
`loadtest.py` spreads its own connections over several processes.

Reproduce it (Redis, migrated Postgres, and a seeded team with high limits):

```bash
uvicorn --app-dir scripts mock_upstream:app --port 18081 --no-access-log &
GW_OPENAI_API_KEY=mock GW_OPENAI_BASE_URL=http://127.0.0.1:18081/v1 \
GW_ANTHROPIC_API_KEY=mock GW_ANTHROPIC_BASE_URL=http://127.0.0.1:18081 \
  uvicorn gateway.main:app --port 8000 --no-access-log &           # add --workers 4 to scale
python scripts/seed.py --team bench-1 --rpm 10000000 --tpm 2000000000 --daily-budget 99999999
python scripts/loadtest.py --key sk-gw-... --concurrency 50 --duration 30 \
  --reconcile --redis-url "$GW_REDIS_URL" --database-url "$GW_DATABASE_URL"
curl -X POST localhost:18081/_control -d '{"openai": "503"}'      # simulate an outage
```

## Observability

- **Grafana** (http://localhost:3000, anonymous viewer) opens on the *LLM Gateway* dashboard. It shows:
  - traffic and error rate;
  - p50/p95/p99 latency and TTFT per provider;
  - fallbacks as from → to, with the reason;
  - breaker state timeline;
  - spend, tokens and rejections per team;
  - audit queue health.
- **Metrics** (`/metrics`): `llm_requests_total`, `llm_request_duration_seconds`, `llm_ttft_seconds`,
  `llm_tokens_total`, `llm_cost_usd_total`, `llm_fallbacks_total`, `llm_provider_errors_total`,
  `llm_circuit_state`, `llm_circuit_transitions_total`, `llm_ratelimit_rejections_total`,
  `llm_audit_queue_depth`, `llm_audit_dropped_total`.
  - **Bounded labels:** labels are limited to provider, model alias and team. Unknown model names are
    folded into `_unknown`.
  - **Breaker state:** read from Redis on each scrape, so every replica reports the shared state.
  - **Alert rules:** in `observability/prometheus/alerts.yml`.
- **Traces:** OpenTelemetry, built on FastAPI's server span.
  - Each provider attempt is a `chat <model>` CLIENT span with `gen_ai.*` attributes: provider, request
    and response model, token usage, finish reasons and `error.type`. There are also `admission` and
    `settle` spans.
  - An incoming `traceparent` is continued.
- **Logs:** JSON, one line per event, with `trace_id` / `span_id`, `request_id` and `team` on every
  line. Each request ends with a `request completed` line that summarises provider, status, tokens,
  cost and latency. Raw keys and prompts are never logged.

## Development

```bash
make install          # uv sync
make test-unit        # ~290 pure unit tests: no Docker, no network (fakeredis runs the real Lua)
TEST_REDIS_URL=… TEST_DATABASE_URL=… make test    # + end-to-end suite (tests/integration/test_e2e.py)
TEST_REDIS_URL=redis://localhost:6379/15 make test-lua             # Lua against real Redis
TEST_DATABASE_URL=postgresql+asyncpg://…/throwaway make test-integration
make lint             # ruff + mypy --strict
```

`TEST_*` URLs must point at throwaway instances, because the tests flush and migrate them.
Without them, tests use testcontainers if Docker is available, and are skipped otherwise.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs lint, the unit tests on Python 3.12
and 3.13, and every integration test against real Redis 8 and Postgres 17 service containers, the
same versions as `docker-compose.yml`. A skipped integration test fails the build, so a missing
service can't produce a green run that tested nothing. A `docker` job builds the production image and runs
the compose stack end to end with a fake OpenAI upstream ([`tests/smoke/run.sh`](tests/smoke/run.sh)):
migrations, seeding, health checks, auth, JSON and streamed chat, exact billing ($0.00018 for two
requests), `/metrics`, and the audit rows in Postgres. Run it locally with `tests/smoke/run.sh`.

```
src/gateway/
  api/            routes (chat, models, admin, health/metrics), auth, SSE helpers
  routing/        router (fallback + retries), circuit breaker, retry math, alias config
  limits/         admission/settlement + Lua scripts (admit, settle, cb_*, budget_sync)
  accounting/     pricing (Decimal), tokenizer, stream meter
  providers/      OpenAI / Anthropic / Ollama adapters + error taxonomy
  logging/        batched Postgres audit writer
  observability/  metrics, tracing, structured logging
  maintenance.py  pricing refresh + budget rehydration loops
```

## Notes and limits

- One uvicorn process per container. Scale with replicas, since all shared state is in
  Redis/Postgres. The process-level fallbacks are the in-process breaker copy used during a Redis
  outage and the pricing cache.
- `GW_FAIL_MODE=closed` (the default) rejects requests with `503` when Redis is unreachable. `open`
  admits them untracked, and budget sync later catches up their spend from Postgres.
- Prices in `config/pricing.yaml` are examples. Check them against the providers' pricing pages.
- `/metrics` is unauthenticated unless `GW_METRICS_TOKEN` is set. Keep it on a private network.
- `GW_LOG_PAYLOADS` is **reserved and not implemented**. Prompts and completions are never stored or
  logged, whatever it is set to. Storing them would need a schema change and a retention/PII policy.

## License

[MIT](LICENSE)

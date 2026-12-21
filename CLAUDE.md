# LLM Gateway — working rules

OpenAI-compatible gateway (`/v1/chat/completions`) with per-team auth, Redis-atomic rate limits/budgets,
provider failover (OpenAI → Anthropic → Ollama) behind Redis-backed circuit breakers.
Python 3.12+, FastAPI, src layout (`src/gateway`). Design doc: README.md (architecture + edge cases).

## Architecture rules (do not break)
- **No floats for money.** Python uses `Decimal`; Redis stores integer **micro-USD** (`INCRBY`); Postgres uses `NUMERIC`.
  Convert at the boundary only. Never `float(cost)`.
- **All rate-limit / budget / breaker state changes happen inside Lua scripts** (`src/gateway/limits/lua/`).
  No read-modify-write from Python. Scripts read time via `redis.call('TIME')` (server clock), never client time.
- **Every key a script touches for a team carries the `{team_id}` hash tag** (cluster-safe, same slot).
  Build keys only through `gateway.redis_keys` — never hand-format key strings elsewhere.
- **Scripts run via EVALSHA**, with transparent reload on `NOSCRIPT` (`gateway.redis_client.LuaScript`).
- **Circuit breaker state lives in Redis** (`gw:cb:{provider}`), shared by all replicas. Only provider-health
  failures (5xx, 429, timeouts, connection errors) count; client 4xx never trips it.
- **Async I/O only on the request path:** `httpx.AsyncClient`, `redis.asyncio`, SQLAlchemy async/asyncpg.
  No `requests`, no sync DB calls, no `time.sleep`.
- **Audit logging never blocks a request:** enqueue to a bounded `asyncio.Queue`; a background writer batches inserts.
  On overflow, drop + increment a metric.
- Retries: exponential backoff with full jitter, deadline-bounded; never retry client 4xx.
- Secrets: API keys stored as SHA-256 hashes only; compare secrets with `hmac.compare_digest`; never log raw keys.
- Prometheus labels must be bounded (provider, model alias, team). Never request_id/api key/user.
- **Settlement invariant** (`api/routes_chat.py`): once admitted, every exit path settles exactly once:
  success → actual usage at the *served* provider's price; failure before output → 0 (refund);
  mid-stream crash / disconnect → prompt + delivered completion tokens only. Settle runs shielded.
- Reservation/request ids are always server-generated (a client-chosen id could replay admit's idempotency).
- Streams commit on the first chunk with real output (not the role preamble); failures before that fail
  over transparently, and pre-commit failures are real HTTP errors, never a 200 stream.
- Redis client fails fast (1 retry). Never restore redis-py's default 10-retry policy on the request path.
- Streaming responses go through `_GuardedStreamingResponse`: cleanup must also run when the body
  generator was never started (client gone before the first byte), or the reservation leaks.
- Budget rehydration (`budget_sync.lua`) only ever *raises* Redis counters to Postgres totals (max
  semantics), so it's safe on every replica at any time. `team_spend_daily` is the durable source.
- The audit writer commits each batch in one transaction (logs + spend upsert + `last_used_at`), so
  retries can't double-count spend.
- Tracing: FastAPI's built-in telemetry owns the HTTP SERVER span; enrich it, don't create a second one.
  Money in span attributes and logs is a string; the Prometheus cost counter is the only float.
- Upstream HTTP uses `GW_UPSTREAM_POOL_SHARDS` pooled httpx clients per provider, round-robin: a single
  httpx pool contends badly past a few dozen concurrent requests. Don't collapse it back to one client.
- Dashboards/alerts may only query metrics the gateway exports (`tests/unit/observability/test_dashboards.py`).

## Commands
- `make install` — `uv sync` (creates `.venv`)
- `make test-unit` — pure unit tests, no Docker (fakeredis + real Lua via lupa)
- `make test-lua` — Lua scripts against real Redis (`REDIS_URL` if set, else testcontainers)
- `make test` — everything; `make lint` — ruff + mypy
- `make migrate` — `alembic upgrade head`

## Test markers
- unmarked = pure unit, must pass with no Docker / network (Lua runs on fakeredis, which embeds Lua 5.1 like Redis).
- `integration` = needs real services (Redis/Postgres). Real-Redis Lua tests are `integration` + `lua`
  (the `[real]` variant of each parametrized Lua test).
- Real services come from `TEST_REDIS_URL` / `TEST_DATABASE_URL` (throwaway only: flushed / migrated
  up and down), else testcontainers; skipped with a reason if neither is available.
- `tests/integration/test_e2e.py` runs the production wiring (`build_state(settings, transport=...)`) with
  fake upstreams speaking real wire formats (`tests/integration/upstream.py`).
- Scripts use the server clock, so tests simulate elapsed time by moving stored timestamps back
  (`LuaHarness.age`). Never add a client-clock override to production scripts.

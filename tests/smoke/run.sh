#!/usr/bin/env bash
# Docker smoke test: build the image, start the compose stack (Postgres, Redis, migrations, gateway)
# with a fake OpenAI upstream, seed a team, then run tests/smoke/check.py against it and confirm the
# audit writer recorded both requests in Postgres. Tears the stack down (volumes included) on exit.
#
#   tests/smoke/run.sh          # needs Docker with compose v2, and uv
set -euo pipefail
cd "$(dirname "$0")/../.."

export GW_ADMIN_TOKEN="${GW_ADMIN_TOKEN:-smoke-$(openssl rand -hex 16)}"
compose=(docker compose -p llm-gateway-smoke -f docker-compose.yml -f tests/smoke/docker-compose.smoke.yml)

cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then
    echo "--- smoke test failed; container logs:"
    "${compose[@]}" logs --no-color migrate gateway fake-openai 2>&1 | tail -200 || true
  fi
  "${compose[@]}" down -v --remove-orphans >/dev/null 2>&1 || true
  exit "$status"
}
trap cleanup EXIT

echo "--- build image and start the stack"
"${compose[@]}" up -d --build gateway

echo "--- wait for the gateway's healthcheck"
for _ in $(seq 1 60); do
  health=$("${compose[@]}" ps --format '{{.Health}}' gateway 2>/dev/null || true)
  [ "$health" = "healthy" ] && break
  sleep 2
done
[ "$health" = "healthy" ] || { echo "gateway never became healthy (last: '${health}')"; exit 1; }

echo "--- seed pricing + a team (scripts/seed.py inside the image)"
seed=$("${compose[@]}" run --rm -T gateway python scripts/seed.py)
key=$(grep -o 'sk-gw-[A-Za-z0-9_-]*' <<<"$seed")
team=$(grep -o '([0-9a-f-]\{36\})' <<<"$seed" | tr -d '()')
if [ -n "${GITHUB_ACTIONS:-}" ]; then echo "::add-mask::$key"; fi
# shellcheck disable=SC2001  # regex replace; ${var//} only takes globs
sed 's/sk-gw-[A-Za-z0-9_-]*/sk-gw-<redacted>/' <<<"$seed"

echo "--- black-box checks"
uv run python tests/smoke/check.py \
  --base-url http://localhost:8000 --api-key "$key" --team-id "$team" --admin-token "$GW_ADMIN_TOKEN"

echo "--- audit log: both requests written to Postgres at the exact cost"
want="2 0.00018000"
for _ in $(seq 1 20); do  # the writer flushes every GW_AUDIT_FLUSH_INTERVAL_S (1s)
  got=$("${compose[@]}" exec -T postgres psql -U gateway -d gateway -tAc \
    "select count(*)||' '||coalesce(sum(cost_usd),0) from request_logs where status='success'")
  [ "$got" = "$want" ] && break
  sleep 1
done
[ "$got" = "$want" ] || { echo "FAIL  request_logs: want '$want', got '$got'"; exit 1; }
echo "PASS  request_logs: $got"
echo "--- smoke test passed"

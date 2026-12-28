"""Black-box checks against a running gateway: health, auth, JSON and streamed chat through a real
provider adapter, and exact billing. Used by ``tests/smoke/run.sh`` (the Docker image + compose
stack in CI); also runs against a gateway started any other way, pointed at ``fake_openai.py``.

    python tests/smoke/check.py --base-url http://localhost:8000 --api-key gw-... \
        --team-id <uuid> --admin-token <token>

The gateway must be freshly seeded: the spend check expects exactly the two requests made here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from decimal import Decimal

import httpx

# Must match tests/smoke/fake_openai.py and the gpt-4o row in config/pricing.yaml.
PROMPT_TOKENS, COMPLETION_TOKENS = 20, 4
INPUT_PER_MTOK, OUTPUT_PER_MTOK = Decimal("2.50"), Decimal("10.00")
COST_PER_REQUEST = (PROMPT_TOKENS * INPUT_PER_MTOK + COMPLETION_TOKENS * OUTPUT_PER_MTOK) / 1_000_000
ANSWER = "Hello from the fake upstream"
CHAT = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Say hello"}]}


def check(name: str, ok: bool, detail: object = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail != "" else ""))
    if not ok:
        sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--api-key", required=True)
    p.add_argument("--team-id", required=True)
    p.add_argument("--admin-token", required=True)
    args = p.parse_args()
    auth = {"Authorization": f"Bearer {args.api_key}"}

    with httpx.Client(base_url=args.base_url, timeout=30) as gw:
        r = gw.get("/healthz")
        check("GET /healthz", r.status_code == 200, r.status_code)

        r = gw.get("/readyz")
        body = r.json()
        check("GET /readyz: redis + postgres ok", r.status_code == 200, body.get("checks"))

        r = gw.post("/v1/chat/completions", json=CHAT, headers={"Authorization": "Bearer gw-wrong"})
        check("wrong api key is rejected", r.status_code == 401, r.status_code)

        r = gw.get("/v1/models", headers=auth)
        ids = [m["id"] for m in r.json().get("data", [])] if r.status_code == 200 else []
        check("GET /v1/models lists gpt-4o", "gpt-4o" in ids, ids)

        r = gw.post("/v1/chat/completions", json=CHAT, headers=auth)
        body = r.json()
        check("JSON chat completion", r.status_code == 200, "" if r.status_code == 200 else r.status_code)
        check("  answer from the upstream", body["choices"][0]["message"]["content"] == ANSWER)
        usage = body.get("usage", {})
        check(
            "  provider usage passed through",
            (usage.get("prompt_tokens"), usage.get("completion_tokens"))
            == (PROMPT_TOKENS, COMPLETION_TOKENS),
            usage,
        )

        parts, done = [], False
        with gw.stream("POST", "/v1/chat/completions", json=CHAT | {"stream": True}, headers=auth) as s:
            check("streamed chat completion", s.status_code == 200, s.status_code)
            check("  served as SSE", s.headers.get("content-type", "").startswith("text/event-stream"))
            for line in s.iter_lines():
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    done = True
                    break
                for choice in json.loads(line[len("data: ") :]).get("choices", []):
                    parts.append(choice.get("delta", {}).get("content") or "")
        check("  streamed answer reassembles", "".join(parts) == ANSWER, "".join(parts))
        check("  stream ends with [DONE]", done)

        admin = {"Authorization": f"Bearer {args.admin_token}"}
        expected = 2 * COST_PER_REQUEST
        spent = None
        for _ in range(20):  # settlement is synchronous, but allow for a slow CI runner
            r = gw.get(f"/admin/teams/{args.team_id}/spend", headers=admin)
            spent = Decimal(r.json()["day_usd"]) if r.status_code == 200 else None
            if spent == expected:
                break
            time.sleep(0.5)
        check(
            f"team billed exactly ${expected} (2 requests, 20 in + 4 out, gpt-4o)", spent == expected, spent
        )

        r = gw.get("/metrics")
        check(
            "GET /metrics exports llm_cost_usd for openai",
            r.status_code == 200 and 'llm_cost_usd_total{provider="openai"' in r.text,
        )


if __name__ == "__main__":
    main()

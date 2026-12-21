from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal

from prometheus_client.parser import text_string_to_metric_families

from gateway.observability.metrics import Metrics, abandoned_targets
from gateway.providers.errors import ProviderUnavailableError
from gateway.schemas.internal import AttemptRecord, RequestRecord
from tests.fakes import completion

from ..api.conftest import Gateway


def sample(m: Metrics, name: str, **labels: str) -> float | None:
    for fam in text_string_to_metric_families(m.render().decode()):
        for s in fam.samples:
            if s.name == name and all(s.labels.get(k) == v for k, v in labels.items()):
                return s.value
    return None


def record(**kw: object) -> RequestRecord:
    base: dict[str, object] = {
        "id": uuid.uuid4(),
        "created_at": datetime.now(UTC),
        "request_id": "req_x",
        "team_id": uuid.uuid4(),
        "api_key_id": uuid.uuid4(),
        "requested_model": "gpt-4o",
        "is_stream": False,
    }
    return RequestRecord(**(base | kw))  # type: ignore[arg-type]


def test_abandoned_targets_dedupes_and_excludes_served() -> None:
    attempts = [
        AttemptRecord("openai", "gpt-4o", "error", retry_n=0, error_kind="unavailable"),
        AttemptRecord("openai", "gpt-4o", "error", retry_n=1, error_kind="timeout"),
        AttemptRecord("x", "m", "skipped_unconfigured"),  # never tried: not a fallback
        AttemptRecord("anthropic", "claude", "skipped_breaker"),
        AttemptRecord("ollama", "llama", "success"),
    ]
    assert abandoned_targets(attempts, "ollama", "llama") == [
        ("openai", "timeout"),
        ("anthropic", "circuit_open"),
    ]


def test_observe_request_success() -> None:
    m = Metrics()
    r = record(
        served_provider="anthropic",
        served_model="claude",
        prompt_tokens=10,
        completion_tokens=4,
        cost_usd=Decimal("0.0005"),
        latency_ms=1500,
        ttft_ms=300,
        is_stream=True,
        attempts=[
            AttemptRecord("openai", "gpt-4o", "error", error_kind="unavailable"),
            AttemptRecord("anthropic", "claude", "success"),
        ],
    )
    m.observe_request(r, team="red", model_label="gpt-4o")

    assert sample(m, "llm_requests_total", model="gpt-4o", provider="anthropic", status="success") == 1
    assert sample(m, "llm_tokens_total", team="red", provider="anthropic", type="prompt") == 10
    assert sample(m, "llm_tokens_total", team="red", provider="anthropic", type="completion") == 4
    assert sample(m, "llm_cost_usd_total", team="red", provider="anthropic") == 0.0005
    assert (
        sample(
            m, "llm_fallbacks_total", from_provider="openai", to_provider="anthropic", reason="unavailable"
        )
        == 1
    )
    assert sample(m, "llm_provider_errors_total", provider="openai", error_class="unavailable") == 1
    assert sample(m, "llm_ttft_seconds_count", provider="anthropic", model="claude") == 1
    assert sample(m, "llm_request_duration_seconds_sum", provider="anthropic", stream="true") == 1.5


def test_rejections_counted_by_reason() -> None:
    m = Metrics()
    m.observe_request(
        record(status="rate_limited", http_status=429, error_code="rpm_exceeded"),
        team="red",
        model_label="gpt-4o",
    )
    assert sample(m, "llm_ratelimit_rejections_total", team="red", reason="rpm_exceeded") == 1
    assert sample(m, "llm_requests_total", provider="none", status="rate_limited") == 1


def test_circuit_transition_sets_gauge() -> None:
    m = Metrics()
    m.init_providers(["openai"])
    m.circuit_transition("openai", "closed", "open")
    assert sample(m, "llm_circuit_state", provider="openai") == 2
    assert (
        sample(m, "llm_circuit_transitions_total", provider="openai", from_state="closed", to_state="open")
        == 1
    )


# ------------------------------------------------------------------------------------ end to end
async def test_metrics_endpoint_after_traffic(gw: Gateway) -> None:
    gw.providers["openai"].complete_script = [ProviderUnavailableError("openai", "down", status_code=503)]
    gw.providers["anthropic"].complete_script = [completion(prompt=10, completion_tokens=5)]
    assert (await gw.chat()).status_code == 200
    assert (await gw.chat(model="no-such-model")).status_code == 404

    r = await gw.client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    m = gw.state.metrics
    assert sample(m, "llm_requests_total", model="gpt-4o", provider="anthropic", status="success") == 1
    # client-chosen model names never become label values
    assert sample(m, "llm_requests_total", model="_unknown", status="client_error") == 1
    assert "no-such-model" not in r.text
    assert sample(m, "llm_fallbacks_total", from_provider="openai", to_provider="anthropic") == 1
    assert sample(m, "llm_provider_errors_total", provider="openai") == 3
    assert (sample(m, "llm_cost_usd_total", team="t", provider="anthropic") or 0) > 0


async def test_breaker_open_visible_in_metrics(gw: Gateway) -> None:
    gw.providers["openai"].complete_script = [ProviderUnavailableError("openai", "down", status_code=503)]
    gw.providers["anthropic"].complete_script = [completion()]
    for _ in range(2):  # 3 attempts each; threshold 5
        await gw.chat()
    await gw.client.get("/metrics")
    m = gw.state.metrics
    assert sample(m, "llm_circuit_state", provider="openai") == 2
    assert (
        sample(m, "llm_circuit_transitions_total", provider="openai", from_state="closed", to_state="open")
        == 1
    )


async def test_metrics_gauge_refreshes_from_shared_redis_state(gw: Gateway) -> None:
    """Another replica opened the breaker: this replica saw no transition but must still report it."""
    from gateway.redis_keys import breaker_key

    await gw.redis.hset(
        breaker_key("anthropic"), mapping={"state": "open", "opened_at_ms": 10**15, "cooldown_ms": 60_000}
    )
    await gw.client.get("/metrics")
    assert sample(gw.state.metrics, "llm_circuit_state", provider="anthropic") == 2


async def test_metrics_token(gw: Gateway) -> None:
    from pydantic import SecretStr

    gw.state.settings = gw.state.settings.model_copy(update={"metrics_token": SecretStr("scrape")})
    assert (await gw.client.get("/metrics")).status_code == 401
    assert (await gw.client.get("/metrics", headers={"Authorization": "Bearer scrape"})).status_code == 200

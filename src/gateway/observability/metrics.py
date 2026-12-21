"""Prometheus metrics. Labels are bounded by configuration (providers, routing aliases, teams), never by
client input: unknown model names are folded into ``_unknown``.

Prometheus samples are floats, so cost is exported as a float here. This is the only place money
leaves ``Decimal``, and it is for display; billing never reads it back.
"""

from __future__ import annotations

from collections.abc import Iterable

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from gateway.schemas.internal import AttemptRecord, RequestRecord

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120)
TTFT_BUCKETS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 30)
STATE_VALUE = {"closed": 0, "half_open": 1, "open": 2}
UNKNOWN_MODEL = "_unknown"
NO_PROVIDER = "none"


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        r = self.registry = registry or CollectorRegistry()
        self.requests = Counter(
            "llm_requests",
            "Chat completion requests by outcome.",
            ["model", "provider", "status"],
            registry=r,
        )
        self.request_duration = Histogram(
            "llm_request_duration_seconds",
            "End-to-end request latency (streams: until the last byte).",
            ["model", "provider", "stream"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.ttft = Histogram(
            "llm_ttft_seconds",
            "Time to first token for streamed responses (includes any failover).",
            ["provider", "model"],
            buckets=TTFT_BUCKETS,
            registry=r,
        )
        self.tokens = Counter("llm_tokens", "Tokens billed.", ["team", "provider", "type"], registry=r)
        self.cost = Counter("llm_cost_usd", "Spend in USD.", ["team", "provider"], registry=r)
        self.fallbacks = Counter(
            "llm_fallbacks",
            "Targets abandoned on the way to the served one.",
            ["from_provider", "to_provider", "reason"],
            registry=r,
        )
        self.provider_errors = Counter(
            "llm_provider_errors", "Failed provider attempts.", ["provider", "error_class"], registry=r
        )
        self.circuit_state = Gauge(
            "llm_circuit_state",
            "Circuit breaker state: 0=closed 1=half_open 2=open.",
            ["provider"],
            registry=r,
        )
        self.circuit_transitions = Counter(
            "llm_circuit_transitions",
            "Circuit breaker state transitions.",
            ["provider", "from_state", "to_state"],
            registry=r,
        )
        self.ratelimit_rejections = Counter(
            "llm_ratelimit_rejections", "Requests rejected by limits/budgets.", ["team", "reason"], registry=r
        )
        self.audit_queue_depth = Gauge(
            "llm_audit_queue_depth", "Audit records waiting to be written.", registry=r
        )
        self.audit_dropped = Counter("llm_audit_dropped", "Audit records lost.", ["reason"], registry=r)
        self.audit_written = Counter("llm_audit_written", "Audit records persisted.", registry=r)
        self.script_reloads = Counter(
            "llm_redis_script_reloads", "Lua scripts reloaded after NOSCRIPT.", ["script"], registry=r
        )

    # --------------------------------------------------------------------------------------- hooks
    def init_providers(self, providers: Iterable[str]) -> None:
        for p in providers:
            self.circuit_state.labels(p).set(0)

    def circuit_transition(self, provider: str, prev: str, new: str) -> None:
        self.circuit_transitions.labels(provider, prev, new).inc()
        self.circuit_state.labels(provider).set(STATE_VALUE.get(new, 0))

    def script_reloaded(self, script: str) -> None:
        self.script_reloads.labels(script).inc()

    def observe_request(self, record: RequestRecord, *, team: str, model_label: str) -> None:
        provider = record.served_provider or NO_PROVIDER
        self.requests.labels(model_label, provider, record.status).inc()
        if record.latency_ms is not None:
            self.request_duration.labels(model_label, provider, str(record.is_stream).lower()).observe(
                record.latency_ms / 1000
            )
        if record.ttft_ms is not None and record.served_provider:
            self.ttft.labels(provider, record.served_model or UNKNOWN_MODEL).observe(record.ttft_ms / 1000)
        if record.served_provider:
            if record.prompt_tokens:
                self.tokens.labels(team, provider, "prompt").inc(record.prompt_tokens)
            if record.completion_tokens:
                self.tokens.labels(team, provider, "completion").inc(record.completion_tokens)
            if record.cost_usd:
                self.cost.labels(team, provider).inc(float(record.cost_usd))
        if record.status in ("rate_limited", "budget_exceeded"):
            self.ratelimit_rejections.labels(team, record.error_code or record.status).inc()
        for a in record.attempts:
            if a.outcome in ("error", "error_mid_stream"):
                self.provider_errors.labels(a.provider, a.error_kind or "unknown").inc()
        for src, reason in abandoned_targets(record.attempts, record.served_provider, record.served_model):
            self.fallbacks.labels(src, provider, reason).inc()

    def render(self) -> bytes:
        return generate_latest(self.registry)


def abandoned_targets(
    attempts: Iterable[AttemptRecord], served_provider: str | None, served_model: str | None
) -> list[tuple[str, str]]:
    """(provider, reason) for each target given up on before the served one, deduplicated per target."""
    out: dict[tuple[str, str], str] = {}
    for a in attempts:
        if (a.provider, a.model) == (served_provider, served_model):
            continue
        if a.outcome == "skipped_breaker":
            out[(a.provider, a.model)] = "circuit_open"
        elif a.outcome == "error":
            out[(a.provider, a.model)] = a.error_kind or "error"
    return [(provider, reason) for (provider, _), reason in out.items()]

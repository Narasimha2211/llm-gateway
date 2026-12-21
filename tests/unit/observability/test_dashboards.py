"""Static checks: the shipped dashboards/alerts only query metrics the gateway actually exports."""

from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import yaml
from prometheus_client.parser import text_string_to_metric_families

from gateway.observability.metrics import Metrics
from gateway.schemas.internal import AttemptRecord, RequestRecord

ROOT = Path(__file__).resolve().parents[3]
OBS = ROOT / "observability"
NAME = re.compile(r"\bllm_[a-z_]+\b")


def exported_names() -> set[str]:
    m = Metrics()
    m.init_providers(["openai"])
    m.circuit_transition("openai", "closed", "open")
    m.script_reloaded("admit")
    m.audit_dropped.labels("queue_full").inc()
    m.audit_written.inc()
    r = RequestRecord(
        id=uuid.uuid4(),
        created_at=datetime.now(UTC),
        request_id="r",
        team_id=uuid.uuid4(),
        api_key_id=uuid.uuid4(),
        requested_model="gpt-4o",
        is_stream=True,
        served_provider="openai",
        served_model="gpt-4o",
        prompt_tokens=1,
        completion_tokens=1,
        cost_usd=Decimal("0.01"),
        latency_ms=10,
        ttft_ms=5,
        attempts=[
            AttemptRecord("anthropic", "c", "error", error_kind="timeout"),
            AttemptRecord("openai", "gpt-4o", "success"),
        ],
    )
    m.observe_request(r, team="t", model_label="gpt-4o")
    m.observe_request(
        RequestRecord(
            id=uuid.uuid4(),
            created_at=datetime.now(UTC),
            request_id="r",
            team_id=uuid.uuid4(),
            api_key_id=uuid.uuid4(),
            requested_model="x",
            is_stream=False,
            status="rate_limited",
        ),
        team="t",
        model_label="_unknown",
    )
    return {s.name for fam in text_string_to_metric_families(m.render().decode()) for s in fam.samples}


def exprs_in_dashboard() -> list[str]:
    dash = json.loads((OBS / "grafana/dashboards/llm-gateway.json").read_text())
    out = [t["expr"] for p in dash["panels"] for t in p.get("targets", [])]
    out += [
        v["query"]["query"] if isinstance(v.get("query"), dict) else str(v.get("query", ""))
        for v in dash["templating"]["list"]
    ]
    return out


def test_dashboard_and_alerts_reference_only_exported_metrics() -> None:
    names = exported_names()
    alerts = yaml.safe_load((OBS / "prometheus/alerts.yml").read_text())
    exprs = exprs_in_dashboard() + [r["expr"] for g in alerts["groups"] for r in g["rules"]]
    used = {n for e in exprs for n in NAME.findall(e)}
    assert used, "no metrics found in dashboards"
    assert used - names == set()


def test_dashboard_panels_have_unique_ids_and_valid_layout() -> None:
    dash = json.loads((OBS / "grafana/dashboards/llm-gateway.json").read_text())
    ids = [p["id"] for p in dash["panels"]]
    assert len(ids) == len(set(ids))
    for p in dash["panels"]:
        g = p["gridPos"]
        assert g["x"] >= 0 and g["x"] + g["w"] <= 24
        if p["type"] != "row":
            assert p["datasource"]["uid"] == "${datasource}"


def test_compose_and_provisioning_parse() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    assert {"gateway", "redis", "postgres", "prometheus", "grafana", "migrate"} <= set(compose["services"])
    assert compose["services"]["ollama"]["profiles"] == ["ollama"]
    prom = yaml.safe_load((OBS / "prometheus/prometheus.yml").read_text())
    assert prom["scrape_configs"][0]["static_configs"][0]["targets"] == ["gateway:8000"]
    ds = yaml.safe_load((OBS / "grafana/provisioning/datasources/prometheus.yml").read_text())
    assert ds["datasources"][0]["uid"] == "prometheus"

"""Pricing, tokenizer, estimator and stream meter."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from gateway.accounting.pricing import (
    ModelPrice,
    PricingNotFoundError,
    PricingTable,
    micro_to_usd,
    usd_to_micro,
)
from gateway.accounting.stream_meter import StreamMeter, is_meaningful
from gateway.accounting.tokenizer import (
    IMAGE_TOKENS,
    HeuristicCounter,
    TiktokenCounter,
    count_prompt_tokens,
    load_counter,
)
from gateway.limits.estimator import Estimator
from gateway.providers.base import ChunkFactory
from gateway.routing.config import RoutingConfig
from gateway.schemas.internal import Target
from gateway.schemas.openai import ChatCompletionRequest, ToolCallDelta, ToolCallFunctionDelta, Usage

ROOT = Path(__file__).resolve().parents[3]
OPENAI = Target("openai", "gpt-4o")
CLAUDE = Target("anthropic", "claude-sonnet-4-5")
LOCAL = Target("ollama", "llama3.1:8b")
PRICES = PricingTable(
    {
        OPENAI: ModelPrice(Decimal("2.50"), Decimal("10.00"), 128_000),
        CLAUDE: ModelPrice(Decimal("3.00"), Decimal("15.00"), 200_000),
        LOCAL: ModelPrice(Decimal(0), Decimal(0), 8_000),
    }
)


def req(**kw: object) -> ChatCompletionRequest:
    kw.setdefault("model", "gpt-4o")
    kw.setdefault("messages", [{"role": "user", "content": "x" * 400}])
    return ChatCompletionRequest.model_validate(kw)


# ------------------------------------------------------------------------------------------ pricing
def test_cost_is_exact_decimal() -> None:
    assert PRICES.cost(OPENAI, 10, 5) == Decimal("0.000075")
    assert PRICES.cost(OPENAI, 1_000_000, 1_000_000) == Decimal("12.50")
    assert isinstance(PRICES.cost(OPENAI, 1, 1), Decimal)


@pytest.mark.parametrize(
    ("usd", "micro"), [("0", 0), ("0.000075", 75), ("0.0000001", 1), ("0.0000019", 2), ("1.25", 1_250_000)]
)
def test_usd_to_micro_rounds_up(usd: str, micro: int) -> None:
    assert usd_to_micro(Decimal(usd)) == micro


def test_micro_to_usd() -> None:
    assert micro_to_usd(75) == Decimal("0.000075")


def test_unknown_model_price_raises() -> None:
    with pytest.raises(PricingNotFoundError):
        PRICES.get(Target("openai", "nope"))


def test_yaml_floats_become_exact_decimals(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text(
        "models:\n"
        "  - {provider: openai, model: a, context_window: 10,\n"
        "     input_per_mtok_usd: 0.1, output_per_mtok_usd: '0.3'}\n"
    )
    price = PricingTable.from_yaml(f).get(Target("openai", "a"))
    assert price.input_per_mtok == Decimal("0.1")
    assert price.output_per_mtok == Decimal("0.3")


def test_shipped_config_prices_every_routing_target() -> None:
    pricing = PricingTable.from_yaml(ROOT / "config/pricing.yaml")
    routing = RoutingConfig.from_yaml(ROOT / "config/routing.yaml")
    assert pricing.missing(routing.targets()) == []


def test_routing_config_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="unknown providers"):
        RoutingConfig.from_dict({"aliases": {"x": [{"provider": "bard", "model": "m"}]}})


# ---------------------------------------------------------------------------------------- tokenizer
def test_heuristic_counter() -> None:
    c = HeuristicCounter()
    assert c.count("") == 0
    assert c.count("abcd") == 1
    assert c.count("abcde") == 2
    assert c.count("é") == 1  # 2 UTF-8 bytes
    assert c.count("日本語") == 3  # 9 bytes: non-Latin counted high (safe for reservations)


def test_prompt_count_includes_overheads_tools_and_images() -> None:
    c = HeuristicCounter()
    base = count_prompt_tokens(req(), c)
    assert base == 3 + 3 + c.count("user") + 100
    with_tools = count_prompt_tokens(
        req(tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]), c
    )
    assert with_tools > base
    with_image = count_prompt_tokens(
        req(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "x" * 400},
                        {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
                    ],
                }
            ]
        ),
        c,
    )
    assert with_image == base + IMAGE_TOKENS


def test_load_counter_heuristic() -> None:
    assert load_counter("heuristic").name == "heuristic"


@pytest.mark.integration  # downloads the encoding on first use unless cached / baked into the image
def test_tiktoken_when_available() -> None:
    try:
        counter = TiktokenCounter()
    except Exception as exc:  # offline with no cached encoding
        pytest.skip(f"tiktoken encoding unavailable: {exc}")
    assert counter.count("hello world") == 2


# ---------------------------------------------------------------------------------------- estimator
def estimator(safety: str = "1.1", default: int = 1000) -> Estimator:
    return Estimator(
        HeuristicCounter(), PRICES, safety_factor=Decimal(safety), default_max_completion_tokens=default
    )


def test_estimate_applies_safety_factor_and_default_completion() -> None:
    est = estimator().estimate(req(), [OPENAI])
    raw = count_prompt_tokens(req(), HeuristicCounter())
    assert est.prompt_tokens == raw
    assert est.reserved_prompt_tokens == -(-raw * 11 // 10)  # ceil(raw * 1.1)
    assert est.completion_tokens == 1000 and est.explicit_max_tokens is None
    assert est.total_tokens == est.reserved_prompt_tokens + 1000


def test_estimate_uses_explicit_max_tokens_and_n() -> None:
    est = estimator().estimate(req(max_completion_tokens=50, max_tokens=10, n=3), [OPENAI])
    assert est.completion_tokens == 150
    assert est.explicit_max_tokens == 50


def test_estimate_reserves_the_most_expensive_target_in_chain() -> None:
    e = estimator()
    chain_cost = e.estimate(req(), [OPENAI, CLAUDE, LOCAL]).cost_micro
    est = e.estimate(req(), [OPENAI])
    claude_cost = usd_to_micro(PRICES.cost(CLAUDE, est.reserved_prompt_tokens, est.completion_tokens))
    assert chain_cost == claude_cost > est.cost_micro
    assert e.estimate(req(), [LOCAL]).cost_micro == 0


def test_safety_factor_below_one_rejected() -> None:
    with pytest.raises(ValueError):
        estimator(safety="0.9")


def test_fits_context_uses_explicit_output_only() -> None:
    e = estimator()
    big = req(messages=[{"role": "user", "content": "x" * 4 * 7_000}])  # ~7k tokens
    assert e.fits_context(LOCAL, e.estimate(big, [LOCAL]))  # default output cap doesn't disqualify
    assert not e.fits_context(LOCAL, e.estimate(big.model_copy(update={"max_tokens": 2_000}), [LOCAL]))
    assert e.fits_context(OPENAI, e.estimate(big.model_copy(update={"max_tokens": 2_000}), [OPENAI]))


# ------------------------------------------------------------------------------------- stream meter
class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


F = ChunkFactory("chatcmpl-1", "m")


def test_meter_prefers_provider_usage_and_records_ttft_on_first_output() -> None:
    clock = Clock()
    m = StreamMeter(HeuristicCounter(), prompt_tokens_estimate=99, clock=clock)
    clock.t = 0.1
    m.observe(F.delta(role=True, content=""))  # role preamble: not the first token
    assert m.ttft_ms is None
    clock.t = 0.25
    m.observe(F.delta(content="Hello"))
    clock.t = 0.9
    m.observe(F.delta(content=" world"))
    m.observe(F.usage(Usage.of(12, 3)))

    assert m.ttft_ms == 250
    u = m.final_usage()
    assert (u.prompt_tokens, u.completion_tokens, u.source) == (12, 3, "provider")


def test_meter_estimates_from_delivered_text_and_tool_args() -> None:
    m = StreamMeter(HeuristicCounter(), prompt_tokens_estimate=40)
    m.observe(F.delta(content="abcd" * 5))  # 5 tokens
    m.observe(
        F.delta(
            tool_calls=[
                ToolCallDelta(index=0, function=ToolCallFunctionDelta(name="fn", arguments='{"a":1}'))
            ]
        )
    )
    u = m.final_usage()
    assert u.source == "estimated"
    assert u.prompt_tokens == 40
    assert u.completion_tokens == HeuristicCounter().count("abcd" * 5 + 'fn{"a":1}')


def test_delivered_usage_prefers_provider_partial_prompt() -> None:
    m = StreamMeter(HeuristicCounter(), prompt_tokens_estimate=40)
    m.observe(F.delta(content="abcdabcd"))
    assert m.delivered_usage(Usage.of(25, 1)).prompt_tokens == 25
    assert m.delivered_usage(Usage.of(0, 0)).prompt_tokens == 40
    assert m.delivered_usage(None).completion_tokens == 2


def test_is_meaningful() -> None:
    assert not is_meaningful(F.delta(role=True, content=""))
    assert is_meaningful(F.delta(content="x"))
    assert is_meaningful(F.delta(finish_reason="stop"))
    assert is_meaningful(F.usage(Usage.of(1, 1)))

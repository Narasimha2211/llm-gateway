from __future__ import annotations

from pydantic import SecretStr

from gateway.providers.registry import build_registry
from gateway.settings import Settings


def _settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)  # type: ignore[call-arg, arg-type]


async def test_providers_without_credentials_are_disabled() -> None:
    reg = build_registry(_settings())
    try:
        assert list(reg) == ["ollama"]
        assert reg.get("openai") is None
    finally:
        await reg.aclose()


async def test_all_providers_with_credentials_and_ollama_cold_start_budget() -> None:
    reg = build_registry(
        _settings(
            openai_api_key=SecretStr("sk"),
            anthropic_api_key=SecretStr("ak"),
            ttft_timeout_s=10,
            ollama_ttft_timeout_s=90,
        )
    )
    try:
        assert set(reg) == {"openai", "anthropic", "ollama"}
        openai, ollama = reg.get("openai"), reg.get("ollama")
        assert openai is not None and openai.timeouts.ttft_s == 10
        assert ollama is not None and ollama.timeouts.ttft_s == 90
    finally:
        await reg.aclose()


async def test_ollama_disabled_with_empty_url() -> None:
    reg = build_registry(_settings(ollama_base_url=""))
    try:
        assert "ollama" not in reg
    finally:
        await reg.aclose()

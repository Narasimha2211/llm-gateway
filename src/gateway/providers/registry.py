"""Builds one pooled ``httpx.AsyncClient`` and one adapter per configured provider."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import httpx

from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.base import Provider, ProviderTimeouts
from gateway.providers.ollama import OllamaProvider
from gateway.providers.openai import OpenAIProvider
from gateway.settings import Settings

log = logging.getLogger(__name__)

# Per shard. Each provider gets ``settings.upstream_pool_shards`` clients used round-robin.
POOL_LIMITS = httpx.Limits(max_connections=100, max_keepalive_connections=32, keepalive_expiry=30)


class ProviderRegistry:
    def __init__(
        self, providers: dict[str, Provider], clients: list[httpx.AsyncClient] | None = None
    ) -> None:
        self._providers = providers
        self._clients = clients or []

    def get(self, name: str) -> Provider | None:
        return self._providers.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._providers

    def __iter__(self) -> Iterator[str]:
        return iter(self._providers)

    async def aclose(self) -> None:
        for client in self._clients:
            await client.aclose()


def build_registry(
    settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None
) -> ProviderRegistry:
    """Providers without credentials are left out, so the router skips them instead of eating 401s.
    ``transport`` is for tests."""
    base = ProviderTimeouts(
        connect_s=settings.connect_timeout_s,
        ttft_s=settings.ttft_timeout_s,
        idle_s=settings.stream_idle_timeout_s,
        total_s=settings.request_deadline_s,
    )
    providers: dict[str, Provider] = {}
    clients: list[httpx.AsyncClient] = []

    def client(base_url: str) -> list[httpx.AsyncClient]:
        shard = [
            httpx.AsyncClient(base_url=base_url, limits=POOL_LIMITS, transport=transport)
            for _ in range(settings.upstream_pool_shards)
        ]
        clients.extend(shard)
        return shard

    if key := settings.openai_api_key.get_secret_value():
        providers["openai"] = OpenAIProvider(client(settings.openai_base_url), base, api_key=key)
    else:
        log.warning("GW_OPENAI_API_KEY not set; openai provider disabled")

    if key := settings.anthropic_api_key.get_secret_value():
        providers["anthropic"] = AnthropicProvider(
            client(settings.anthropic_base_url),
            base,
            api_key=key,
            api_version=settings.anthropic_version,
            default_max_tokens=settings.default_max_completion_tokens,
        )
    else:
        log.warning("GW_ANTHROPIC_API_KEY not set; anthropic provider disabled")

    if settings.ollama_base_url:
        # Local models cold-start (load weights) on first use: give them a longer TTFT budget.
        ollama_timeouts = ProviderTimeouts(
            connect_s=base.connect_s,
            ttft_s=max(base.ttft_s, settings.ollama_ttft_timeout_s),
            idle_s=base.idle_s,
            total_s=base.total_s,
        )
        providers["ollama"] = OllamaProvider(client(settings.ollama_base_url), ollama_timeouts)

    return ProviderRegistry(providers, clients)

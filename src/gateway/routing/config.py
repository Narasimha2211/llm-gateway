"""Model aliases → ordered fallback chains, loaded from ``config/routing.yaml``."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from gateway.schemas.internal import Target

KNOWN_PROVIDERS = frozenset({"openai", "anthropic", "ollama"})


class _TargetIn(BaseModel):
    provider: str
    model: str = Field(min_length=1)


class _RoutingIn(BaseModel):
    aliases: dict[str, list[_TargetIn]] = Field(min_length=1)


class RoutingConfig:
    def __init__(self, aliases: dict[str, tuple[Target, ...]]) -> None:
        self.aliases = aliases

    @classmethod
    def from_dict(cls, raw: object) -> RoutingConfig:
        parsed = _RoutingIn.model_validate(raw)
        aliases: dict[str, tuple[Target, ...]] = {}
        for alias, targets in parsed.aliases.items():
            if not targets:
                raise ValueError(f"alias {alias!r} has an empty fallback chain")
            unknown = {t.provider for t in targets} - KNOWN_PROVIDERS
            if unknown:
                raise ValueError(f"alias {alias!r} references unknown providers {sorted(unknown)}")
            aliases[alias] = tuple(Target(t.provider, t.model) for t in targets)
        return cls(aliases)

    @classmethod
    def from_yaml(cls, path: Path) -> RoutingConfig:
        return cls.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))

    def resolve(self, alias: str) -> tuple[Target, ...] | None:
        return self.aliases.get(alias)

    def targets(self) -> Iterable[Target]:
        seen: set[Target] = set()
        for chain in self.aliases.values():
            for t in chain:
                if t not in seen:
                    seen.add(t)
                    yield t
